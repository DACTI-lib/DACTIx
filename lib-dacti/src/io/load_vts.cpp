#include <cmath>
#include <filesystem>
#include <vtkCellData.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkXMLStructuredGridReader.h>

#include "load_vts.hpp"

namespace dacti::io::_intern {
	// Read a VTK structured grid from a .vts (XML) or .vtk (legacy) file.
	// Returns nullptr on failure.
	vtkSmartPointer<vtkStructuredGrid> read_vts(const std::string &path) {
		const std::string ext = std::filesystem::path(path).extension().string();
		if (ext != ".vts") {
			spdlog::error("read_vts: only .vts files are supported");
			return nullptr;
		}

		vtkNew<vtkXMLStructuredGridReader> reader;
		reader->SetFileName(path.c_str());
		reader->Update();
		vtkSmartPointer<vtkStructuredGrid> grid = reader->GetOutput();

		if (!grid || grid->GetNumberOfPoints() == 0) {
			spdlog::error("read_vts: failed to read '{}'", path);
			return nullptr;
		}

		int pts_per_dim[3];
		grid->GetDimensions(pts_per_dim);
		spdlog::info("read structured data from '{}': dims={}x{}x{}, points={}, cells={}",
		             path,
		             pts_per_dim[0],
		             pts_per_dim[1],
		             pts_per_dim[2],
		             grid->GetNumberOfPoints(),
		             grid->GetNumberOfCells());

		return grid;
	}

	// Retrieve a named double array from cell data, or nullptr if absent / wrong type.
	vtkDoubleArray *get_cell_array(vtkStructuredGrid *grid, const std::string &name) {
		return vtkDoubleArray::SafeDownCast(
		    grid->GetCellData()->GetAbstractArray(name.c_str()));
	}

	// Retrieve a named double array from point data, or nullptr if absent / wrong type.
	vtkDoubleArray *get_point_array(vtkStructuredGrid *grid, const std::string &name) {
		return vtkDoubleArray::SafeDownCast(
		    grid->GetPointData()->GetAbstractArray(name.c_str()));
	}

	// Extract the physical coordinates of all points into a flat array [x0,y0,z0, x1,y1,z1, ...].
	std::vector<vect<3>> get_points(vtkStructuredGrid *grid) {
		vtkPoints *pts    = grid->GetPoints();
		const vtkIdType n = pts->GetNumberOfPoints();
		std::vector<vect<3>> out(n);
		for (vtkIdType i = 0; i < n; ++i) {
			double p[3];
			pts->GetPoint(i, p);
			out[i] = {p[0], p[1], p[2]};
		}
		return out;
	}

	// Blank cells where the named cell-data scalar field is NaN so that
	// vtkCellDataToPointData excludes them from interpolation stencils,
	// preventing NaN from leaking into adjacent valid cells.
	void blank_nan_cells(vtkStructuredGrid *grid, const std::string &field_name) {
		auto *arr = vtkDoubleArray::SafeDownCast(
		    grid->GetCellData()->GetAbstractArray(field_name.c_str()));
		if (!arr) return;

		const vtkIdType nc = grid->GetNumberOfCells();
		for (vtkIdType i = 0; i < nc; ++i) {
			if (std::isnan(arr->GetValue(i)))
				grid->BlankCell(i);
		}
	}

	// Sample a structured grid's cell data at 3-D points, piecewise constant (the
	// containing cell's value). Arrays go to the output's point data; points outside
	// the grid or in a blanked cell are flagged in "vtkValidPointMask".
	vtkSmartPointer<vtkPolyData> probe_vts(
	    vtkStructuredGrid *grid,
	    const std::vector<vect<3>> &points) {
		const vtkIdType n = static_cast<vtkIdType>(points.size());

		vtkNew<vtkPoints> pts;
		pts->SetNumberOfPoints(n);
		for (vtkIdType i = 0; i < n; ++i)
			pts->SetPoint(i, points[i][0], points[i][1], points[i][2]);

		auto output = vtkSmartPointer<vtkPolyData>::New();
		output->SetPoints(pts);

		// Clone the structure of each source cell-data array into the output point data.
		auto *src_cd    = grid->GetCellData();
		const int n_arr = src_cd->GetNumberOfArrays();
		std::vector<vtkDoubleArray *> out_arr(n_arr, nullptr);
		for (int a = 0; a < n_arr; ++a) {
			auto *src = vtkDoubleArray::SafeDownCast(src_cd->GetAbstractArray(a));
			if (!src) continue;
			auto dst = vtkSmartPointer<vtkDoubleArray>::New();
			dst->SetName(src_cd->GetArrayName(a));
			dst->SetNumberOfComponents(src->GetNumberOfComponents());
			dst->SetNumberOfTuples(n);
			out_arr[a] = dst;
			output->GetPointData()->AddArray(dst);
		}

		auto mask = vtkSmartPointer<vtkUnsignedCharArray>::New();
		mask->SetName("vtkValidPointMask");
		mask->SetNumberOfTuples(n);
		output->GetPointData()->AddArray(mask);

		// Tolerance for FindCell so points exactly on a face/center are not rejected.
		double bounds[6];
		grid->GetBounds(bounds);
		double diag2 = 0.0;
		for (int d = 0; d < 3; ++d) {
			const double e  = bounds[2 * d + 1] - bounds[2 * d];
			diag2          += e * e;
		}
		const double tol2 = 1e-12 * diag2;

		double weights[8], pcoords[3];
		int subId;
		for (vtkIdType i = 0; i < n; ++i) {
			double x[3]         = {points[i][0], points[i][1], points[i][2]};
			const vtkIdType cid = grid->FindCell(x, nullptr, 0, tol2, subId, pcoords, weights);
			const bool valid    = cid >= 0 && grid->IsCellVisible(cid);
			mask->SetValue(i, valid ? 1 : 0);

			for (int a = 0; a < n_arr; ++a) {
				if (!out_arr[a]) continue;
				auto *src    = vtkDoubleArray::SafeDownCast(src_cd->GetAbstractArray(a));
				const int nc = out_arr[a]->GetNumberOfComponents();
				for (int c = 0; c < nc; ++c)
					out_arr[a]->SetComponent(i, c, valid ? src->GetComponent(cid, c) : 0.0);
			}
		}

		return output;
	}

}    // namespace dacti::io::_intern