#pragma once

#include "algebra.hpp"
#include <Eigen/Dense>

namespace dacti::mesh {
	template<int ND>
	Eigen::RowVector3d to_row3(const vect<ND> &v) {
		Eigen::RowVector3d r = Eigen::RowVector3d::Zero();
		for (int i = 0; i < ND; ++i) r[i] = v[i];
		return r;
	}

	inline Eigen::Vector3d to_vec3(const vect<3> &v) {
		Eigen::Vector3d r = Eigen::Vector3d::Zero();
		for (int i = 0; i < 3; ++i) r[i] = v[i];
		return r;
	}

	inline vect<3> from_vec3(const Eigen::Vector3d &v) {
		vect<3> r;
		for (int i = 0; i < 3; ++i) r[i] = v[i];
		return r;
	}

	inline vect<3> from_row3(const Eigen::RowVector3d &v) {
		vect<3> r;
		for (int i = 0; i < 3; ++i) r[i] = v[i];
		return r;
	}
}    // namespace dacti::mesh