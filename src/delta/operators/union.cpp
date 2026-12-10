#include "delta/delta_operator.hpp"
#include "core/openivm_debug.hpp"
#include "duckdb/planner/operator/logical_set_operation.hpp"

namespace duckdb {

DeltaPlanFragment CompileUnionDelta(DeltaOperatorInput input) {
	LogDeltaOperatorStrategy(input, DeltaOperatorStrategy::UNION_ALL_LINEAR);
	OPENIVM_DEBUG_PRINT("[DeltaUnion] Rewriting UNION ALL node, %zu children\n", input.plan->children.size());

	auto &set_op = input.plan->Cast<LogicalSetOperation>();
	if (!set_op.setop_all) {
		throw NotImplementedException("UNION without ALL is not supported for delta compilation");
	}
	if (input.plan->children.empty()) {
		throw InternalException("UNION delta compilation requires at least one child");
	}

	bool zero_weight_markers = false;
	for (auto &child : input.plan->children) {
		auto fragment = input.CompileChild(child, input.root);
		zero_weight_markers = zero_weight_markers || fragment.zero_weight_markers;
		child = std::move(fragment.op);
	}

	// Update the UNION's column count to match the rewritten children (which now include multiplicity).
	// Use GetColumnBindings().size() to preserve the UNION's own output bindings for parent operators.
	set_op.column_count = input.plan->children[0]->GetColumnBindings().size();
	input.plan->ResolveOperatorTypes();

	auto new_mul_binding = input.plan->GetColumnBindings().back();

	OPENIVM_DEBUG_PRINT("[DeltaUnion] Done, mul_binding: table=%lu col=%lu\n",
	                    (unsigned long)new_mul_binding.table_index.index,
	                    (unsigned long)new_mul_binding.column_index.GetIndex());
	DeltaPlanFragment result(std::move(input.plan), new_mul_binding);
	result.zero_weight_markers = zero_weight_markers;
	return result;
}

} // namespace duckdb
