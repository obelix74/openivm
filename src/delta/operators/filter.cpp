#include "delta/delta_operator.hpp"

#include <algorithm>
#include "core/openivm_debug.hpp"
#include "delta/operators/join.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"

namespace duckdb {

namespace {

bool ReferencesAny(const Expression &expr, const column_binding_set_t &bindings) {
	bool found = false;
	ExpressionIterator::VisitExpression<BoundColumnRefExpression>(
	    expr, [&](const BoundColumnRefExpression &colref) { found = found || bindings.count(colref.Binding()); });
	return found;
}

// Bindings that an outer join below `op` can NULL-pad, followed through projections that read them.
void CollectNullPaddedBindings(LogicalOperator &op, column_binding_set_t &bindings) {
	for (auto &child : op.children) {
		CollectNullPaddedBindings(*child, bindings);
	}
	if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN || op.type == LogicalOperatorType::LOGICAL_ANY_JOIN) {
		auto join_type = op.Cast<LogicalJoin>().join_type;
		for (idx_t side = 0; side < 2; side++) {
			if ((join_type == JoinType::OUTER || join_type == (side == 0 ? JoinType::RIGHT : JoinType::LEFT))) {
				for (auto &binding : op.children[side]->GetColumnBindings()) {
					bindings.insert(binding);
				}
			}
		}
	} else if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
		auto &projection = op.Cast<LogicalProjection>();
		for (idx_t i = 0; i < projection.expressions.size(); i++) {
			if (ReferencesAny(*projection.expressions[i], bindings)) {
				bindings.insert(ColumnBinding(projection.table_index, ProjectionIndex(i)));
			}
		}
	}
}

} // namespace

DeltaPlanFragment CompileFilterDelta(DeltaOperatorInput input) {
	OPENIVM_DEBUG_PRINT("[DeltaFilter] Rewriting FILTER node, %zu filter expressions\n",
	                    input.plan->expressions.size());

	// HAVING clause: FILTER above AGGREGATE (possibly with intermediate PROJECTIONs).
	// Strip the filter from the delta plan — the delta only needs to identify affected
	// groups, not evaluate the HAVING condition. Group-recompute re-evaluates HAVING.
	if (!input.plan->expressions.empty()) {
		auto *walk = input.plan->children[0].get();
		// CREATE-time normalization usually removes HAVING. This remains for copied/internal plans whose exact
		// PROJECTION chain is a planner-shape contract rather than independently observable SQL behavior.
		while (walk->type == LogicalOperatorType::LOGICAL_PROJECTION && // mull-ignore: cxx_eq_to_ne
		       !walk->children.empty()) {                               // mull-ignore: cxx_remove_negation
			walk = walk->children[0].get();
		}
		if (walk->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) { // mull-ignore: cxx_eq_to_ne
			LogDeltaOperatorStrategy(input, DeltaOperatorStrategy::FILTER_HAVING_STRIP);
			OPENIVM_DEBUG_PRINT("[DeltaFilter] HAVING filter above AGGREGATE -- stripping from delta\n");
			return input.CompileChild(input.plan->children[0], input.root);
		}
	}

	// A key-recompute projection over an outer join (BuildLeftJoinProjectionRefresh) reads its delta rows to find
	// the preserved-side keys whose output may change. A predicate on NULL-padded columns is not linear in the
	// NULL-supplying input: a match it rejects can still retract the key's NULL-padded row (#334). Rows the
	// predicate rejects therefore stay in the delta with weight 0, which names their key without adding rows.
	bool keep_rejected_keys = false;
	if (!input.copied_subtree && input.context.model.type == RefreshType::SIMPLE_PROJECTION) {
		column_binding_set_t null_padded;
		CollectNullPaddedBindings(*input.plan->children[0], null_padded);
		keep_rejected_keys =
		    std::any_of(input.plan->expressions.begin(), input.plan->expressions.end(),
		                [&](const unique_ptr<Expression> &expr) { return ReferencesAny(*expr, null_padded); });
	}
	LogDeltaOperatorStrategy(input, keep_rejected_keys ? DeltaOperatorStrategy::FILTER_OUTER_JOIN_KEY_MARKER
	                                                   : DeltaOperatorStrategy::FILTER_LINEAR);

	auto &child = input.plan->children[0];
	auto child_mul = [&] {
		if (input.copied_subtree && child->type == LogicalOperatorType::LOGICAL_GET) {
			auto &get = child->Cast<LogicalGet>();
			if (!get.projection_ids.empty() && get.GetTable()) {
				// Positional maps in the join term expect the scan's visible layout through the filter.
				OPENIVM_DEBUG_PRINT("[DeltaFilter] Preserving projected scan bindings in join term\n");
				DeltaSourceCache source_cache;
				return CompileRegularLeafDelta(input, input.context.input.context, input.context.input.optimizer.binder,
				                               child, input.root, source_cache);
			}
		}
		return input.CompileChild(child, input.root);
	}();
	child = std::move(child_mul.op);
	ColumnBinding child_mul_binding = child_mul.mul_binding;

	if (input.plan->expressions.empty()) {
		OPENIVM_DEBUG_PRINT("[DeltaFilter] Empty filter, passing through child directly\n");
		input.plan->children[0]->Verify(input.context.input.context);
		return {std::move(input.plan->children[0]), child_mul_binding};
	}

	if (keep_rejected_keys) {
		auto &filter = input.plan->Cast<LogicalFilter>();
		auto original_bindings = input.plan->GetColumnBindings();
		input.plan->children[0]->ResolveOperatorTypes();
		auto &child_types = input.plan->children[0]->types;
		unique_ptr<Expression> predicate = std::move(filter.expressions[0]);
		for (idx_t i = 1; i < filter.expressions.size(); i++) {
			predicate = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND, std::move(predicate),
			                                                  std::move(filter.expressions[i]));
		}
		vector<unique_ptr<Expression>> expressions;
		vector<ColumnBinding> kept;
		for (auto &binding : original_bindings) {
			if (binding == child_mul_binding) {
				continue;
			}
			auto position = FindBindingPosition(*input.plan->children[0], binding, "DeltaFilter");
			expressions.push_back(make_uniq<BoundColumnRefExpression>(child_types[position], binding));
			kept.push_back(binding);
		}
		expressions.push_back(make_uniq<BoundCaseExpression>(
		    std::move(predicate), make_uniq<BoundColumnRefExpression>(input.mul_type, child_mul_binding),
		    make_uniq<BoundConstantExpression>(Value::INTEGER(0))));
		auto projection = make_uniq<LogicalProjection>(input.context.input.optimizer.binder.GenerateTableIndex(),
		                                               std::move(expressions));
		projection->children.push_back(std::move(input.plan->children[0]));
		projection->ResolveOperatorTypes();
		auto projection_bindings = projection->GetColumnBindings();
		input.plan = std::move(projection);
		auto mul_binding = ReplaceJoinOutputBindings(*input.root, *input.plan, kept, projection_bindings);
		OPENIVM_DEBUG_PRINT("[DeltaFilter] Kept outer-join keys rejected by the predicate with weight 0\n");
		return {std::move(input.plan), mul_binding};
	}

	auto plan_as_filter = unique_ptr_cast<LogicalOperator, LogicalFilter>(std::move(input.plan));
	plan_as_filter->ResolveOperatorTypes();
	if (!plan_as_filter->projection_map.empty()) {
		OPENIVM_DEBUG_PRINT("[DeltaFilter] Filter has projection_map, adding mul column index\n");
		plan_as_filter->projection_map.emplace_back(
		    FindBindingPosition(*plan_as_filter->children[0], child_mul_binding, "DeltaFilter"));
	}
	OPENIVM_DEBUG_PRINT("[DeltaFilter] Done, mul_binding: table=%lu col=%lu\n",
	                    (unsigned long)child_mul_binding.table_index.index,
	                    (unsigned long)child_mul_binding.column_index.GetIndex());
	return {std::move(plan_as_filter), child_mul_binding};
}

} // namespace duckdb
