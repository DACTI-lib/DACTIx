#pragma once

#include <spdlog/spdlog.h>
#include <string>
#include <vtkDoubleArray.h>
#include <vtkPolyData.h>
#include <vtkSmartPointer.h>
#include <vtkStructuredGrid.h>
#include <vtkUnsignedCharArray.h>

#include "../solver.hpp"
#include "utils.hpp"

namespace dacti::io {

	namespace _intern {
		// Read a VTK structured grid from a .vts (XML) or .vtk (legacy) file.
		vtkSmartPointer<vtkStructuredGrid> read_vts(const std::string &path);

		// Retrieve a named double array from cell data, or nullptr if absent / wrong type.
		vtkDoubleArray *get_cell_array(vtkStructuredGrid *grid, const std::string &name);

		// Retrieve a named double array from point data, or nullptr if absent / wrong type.
		vtkDoubleArray *get_point_array(vtkStructuredGrid *grid, const std::string &name);

		// Extract the physical coordinates of all points into a flat array [x0,y0,z0, x1,y1,z1, ...].
		std::vector<vect<3>> get_points(vtkStructuredGrid *grid);

		// Blank cells where the named cell-data scalar field is NaN
		void blank_nan_cells(vtkStructuredGrid *grid, const std::string &field_name);

		// Interpolate a structured grid at arbitrary 3-D physical points.
		vtkSmartPointer<vtkPolyData> probe_vts(vtkStructuredGrid *grid, const std::vector<vect<3>> &points);
	}    // namespace _intern


	// ----- load a .vts structure grid data to solver -------------------------
	// Cells outside the reference domain (masked out) keep their current state.
	// Expected field names: "density", "pressure", "velocity" (3-D vector).
	// -------------------------------------------------------------------------
	template<typename EQ>
	void load_vts(const std::string &path_ref,
	              Solver<EQ> &solver) {
		constexpr int ND = EQ::ND;
		using prim_t     = prim_t<EQ>;
		using vect_t     = vect<ND>;

		// ----- read structured grid data and pre-process -------------------------
		auto grid = _intern::read_vts(path_ref);
		if (!grid) {
			spdlog::error("load_reference_data: '{}' not found", path_ref);
			throw std::runtime_error("cannot load reference data");
		}

		_intern::blank_nan_cells(grid, "density");
		_intern::blank_nan_cells(grid, "pressure");
		_intern::blank_nan_cells(grid, "velocity");

		// ----- interpolate reference data to cell centers ------------------------
		const int N = static_cast<int>(solver.W_arr.size());
		std::vector<vect<3>> centers(N);
		for (int i = 0; i < N; ++i) {
			const vect_t center = solver.mesh.cell_center(i);
			for (int dim = 0; dim < ND; dim++)
				centers[i][dim] = center[dim];
		}

		auto result = _intern::probe_vts(grid, centers);

		// ----- extract fields from interpolated reference data -------------------
		auto *pd      = result->GetPointData();
		auto *rho_arr = get_vtk_array(pd, "density");
		auto *vel_arr = get_vtk_array(pd, "velocity");
		auto *p_arr   = get_vtk_array(pd, "pressure");
		auto *mask    = get_vtk_array<vtkUnsignedCharArray>(pd, "vtkValidPointMask");

		if (!rho_arr || !p_arr || !vel_arr) {
			spdlog::error("load_reference_data: missing fields in '{}'", path_ref);
			return;
		}
		if (vel_arr->GetNumberOfComponents() < ND) {
			spdlog::error("load_reference_data: 'velocity' has {} components, need at least {}",
			              vel_arr->GetNumberOfComponents(),
			              ND);
			return;
		}

		for (int i = 0; i < N; ++i) {
			if (mask && !mask->GetValue(i)) continue;
			prim_t W = vtk_to_primitive<EQ>(rho_arr, vel_arr, p_arr, i);

			solver.W_arr[i] = W;
			solver.U_arr[i] = solver.eqn.to_solution(W);
		}
	}
}    // namespace dacti::io
