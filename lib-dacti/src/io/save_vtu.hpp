#pragma once
// ----------------------------------------------------------------------------
// Parallel output: one .vtu piece per rank (owned cells only), plus a .pvtu index.
// ----------------------------------------------------------------------------
#include <fstream>
#include <string>
#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkDoubleArray.h>
#include <vtkNew.h>
#include <vtkPoints.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridWriter.h>

#include "driver/observe.hpp"
#include "utils.hpp"

namespace dacti::io {

	namespace _intern {

		// The .pvtu index, written here since VTK's P-writer lists only one piece.
		inline void _write_pvtu(const std::string &path,
		                        int n_pieces,
		                        const std::vector<std::string> &cell_arrays) {
			std::string stem = path;
			const auto slash = stem.find_last_of('/');
			if (slash != std::string::npos) stem = stem.substr(slash + 1);
			const auto dot = stem.find_last_of('.');
			if (dot != std::string::npos) stem = stem.substr(0, dot);

			std::ofstream f(path);
			f << "<?xml version=\"1.0\"?>\n"
			  << "<VTKFile type=\"PUnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
			  << "  <PUnstructuredGrid GhostLevel=\"0\">\n"
			  << "    <PPoints>\n"
			  << "      <PDataArray type=\"Float64\" NumberOfComponents=\"3\"/>\n"
			  << "    </PPoints>\n"
			  << "    <PCellData>\n";
			for (const auto &name: cell_arrays)
				f << "      <PDataArray type=\"Float64\" Name=\"" << name << "\"/>\n";
			f << "    </PCellData>\n";
			for (int p = 0; p < n_pieces; p++)
				f << "    <Piece Source=\"" << stem << "_" << p << ".vtu\"/>\n";
			f << "  </PUnstructuredGrid>\n"
			  << "</VTKFile>\n";
		}

	}    // namespace _intern

	// State: a Solver, or an io::Snapshot of one
	template<typename State>
	void save_vtu(const std::string &path,
	              const State &solver,
	              const std::vector<driver::field_observer_t<typename State::eq_t>> &extra_fields = {}) {
		using EQ         = typename State::eq_t;
		constexpr int ND = EQ::ND;
		const auto &mesh = solver.mesh;

		vtkNew<vtkPoints> points;
		vtkNew<vtkCellArray> cells;
		vtkNew<vtkUnstructuredGrid> grid;

		// ----- fields ---------------------------------------------------------
		std::vector<std::string> names{"density"};
		const char *vel[3] = {"velocity_x", "velocity_y", "velocity_z"};
		for (int d = 0; d < ND; d++) names.emplace_back(vel[d]);
		names.emplace_back("pressure");
		names.emplace_back("temperature");
		names.emplace_back("tree_level");
		names.emplace_back("rank");
		for (const auto &[name, _]: extra_fields) names.push_back(name);

		std::vector<vtkSmartPointer<vtkDoubleArray>> arrays;
		for (const auto &n: names) {
			auto a = vtkSmartPointer<vtkDoubleArray>::New();
			a->SetName(n.c_str());
			arrays.push_back(a);
		}

		// ----- one cell per owned, active leaf --------------------------------
		const int NPTS = 1 << ND;
		for (const idtype i: solver.cell_view_own()) {
			if (!mesh.is_active(i)) continue;

			const auto c    = mesh.cell_center(i);
			const scalar h2 = 0.5 * mesh.cell_size(i);

			// corner k takes the low or high side of each axis from its bits, in
			// the order VTK's quad and hexahedron both expect once the third bit
			// is the vertical one
			vtkIdType ids[8];
			for (int k = 0; k < NPTS; k++) {
				const int order[8] = {0, 1, 3, 2, 4, 5, 7, 6};    // ccw around each face
				const int b        = order[k];
				double p[3]        = {0.0, 0.0, 0.0};
				for (int d = 0; d < ND; d++)
					p[d] = c[d] + ((b >> d) & 1 ? h2 : -h2);
				ids[k] = points->InsertNextPoint(p);
			}
			cells->InsertNextCell(NPTS, ids);

			const auto &W = solver.W_arr[i];
			size_t a      = 0;
			arrays[a++]->InsertNextValue(W.rho());
			for (int d = 0; d < ND; d++) arrays[a++]->InsertNextValue(W.u(d));
			arrays[a++]->InsertNextValue(W.p());
			arrays[a++]->InsertNextValue(solver.eqn.temperature(W));
			arrays[a++]->InsertNextValue(mesh.tree[i].level);
			arrays[a++]->InsertNextValue(solver.mpi.rank);
			for (const auto &[_, fn]: extra_fields)
				arrays[a++]->InsertNextValue(fn(i, W, solver.eqn));
		}

		const int cell_type = (ND == 1) ? VTK_LINE : (ND == 2) ? VTK_QUAD
		                                                       : VTK_HEXAHEDRON;
		grid->SetPoints(points);
		grid->SetCells(cell_type, cells);
		for (const auto &a: arrays) grid->GetCellData()->AddArray(a);

		// ----- write ----------------------------------------------------------
		const int rank = solver.mpi.rank, n_ranks = solver.mpi.size;

		std::string stem = path;
		const auto dot   = stem.find_last_of('.');
		if (dot != std::string::npos) stem = stem.substr(0, dot);

		const std::string piece = (n_ranks <= 1) ? stem + ".vtu"
		                                         : stem + "_" + std::to_string(rank) + ".vtu";
		check_path(piece);

		vtkNew<vtkXMLUnstructuredGridWriter> writer;
		writer->SetFileName(piece.c_str());
		writer->SetInputData(grid);
		writer->SetDataModeToBinary();
		writer->Write();

		if (n_ranks > 1 && rank == 0)
			_intern::_write_pvtu(stem + ".pvtu", n_ranks, names);
	}

}    // namespace dacti::io
