#ifndef OPENIVM_DELTA_PLAN_FRAGMENT_HPP
#define OPENIVM_DELTA_PLAN_FRAGMENT_HPP

#include "duckdb.hpp"
#include "duckdb/planner/column_binding.hpp"

namespace duckdb {

struct DeltaPlanFragment {
	DeltaPlanFragment(unique_ptr<LogicalOperator> op_, ColumnBinding mul_binding_)
	    : op(std::move(op_)), mul_binding(mul_binding_) {
	}

	unique_ptr<LogicalOperator> op;
	ColumnBinding mul_binding;
	//! Rows of weight 0 mark outer-join keys a filter rejected (#334). Operators above must not evaluate
	//! expressions on them: the original query never does.
	bool zero_weight_markers = false;
};

} // namespace duckdb

#endif // OPENIVM_DELTA_PLAN_FRAGMENT_HPP
