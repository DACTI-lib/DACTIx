#pragma once

#include "variable.hpp"
#include <filesystem>
#include <vtkDoubleArray.h>
#include <vtkPointData.h>

namespace dacti::io {
	// ----- create output directory if not exist ----------------------------------
	inline void check_path(const std::string &path) {
		auto sep = path.rfind('/');
		if (sep != std::string::npos) {
			std::filesystem::create_directories(path.substr(0, sep));
		}
	}

	// retrieve a named array from point data, downcast to ArrayT (default
	// vtkDoubleArray); returns nullptr if the field is absent or the wrong type.
	template<typename ArrayT = vtkDoubleArray>
	ArrayT *get_vtk_array(vtkPointData *pd, const char *name) {
		return ArrayT::SafeDownCast(pd->GetAbstractArray(name));
	}

	template<int ND>
	vect<ND> vtk_to_velocity(vtkDoubleArray *vel, int i) {
		vect<ND> u;
		double v[4];
		vel->GetTuple(i, v);
		for (int d = 0; d < ND; d++)
			u[d] = v[d];
		return u;
	}

	template<typename EQ>
	prim_t<EQ> vtk_to_primitive(vtkDoubleArray *rho,
	                            vtkDoubleArray *vel,
	                            vtkDoubleArray *p,
	                            int i) {
		prim_t<EQ> W;
		W.rho() = rho->GetValue(i);
		W.p()   = p->GetValue(i);
		auto u  = vtk_to_velocity<EQ::ND>(vel, i);
		for (int d = 0; d < EQ::ND; d++)
			W.u(d) = u[d];
		return W;
	}
}    // namespace dacti::io