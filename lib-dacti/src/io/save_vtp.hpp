#pragma once

#include "io/utils.hpp"
#include "mesh/object.hpp"
#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkDoubleArray.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkXMLPolyDataWriter.h>

namespace dacti::io {
	enum class NormalSource {
		PerVertex,
		PerFace
	};

	inline void save_vtp(const std::string &path,
	                     const mesh::Object &obj,
	                     std::optional<NormalSource> normals) {
		const auto &surf = obj.surface;
		vtkNew<vtkPoints> pts;
		pts->SetNumberOfPoints(surf.V.rows());
		for (Eigen::Index i = 0; i < surf.V.rows(); ++i)
			pts->SetPoint(i, surf.V(i, 0), surf.V(i, 1), surf.V(i, 2));

		vtkNew<vtkCellArray> tris;
		tris->Allocate(surf.F.rows());
		for (Eigen::Index i = 0; i < surf.F.rows(); ++i) {
			vtkIdType ids[3] = {surf.F(i, 0), surf.F(i, 1), surf.F(i, 2)};
			tris->InsertNextCell(3, ids);
		}

		vtkNew<vtkPolyData> poly;
		poly->SetPoints(pts);
		poly->SetPolys(tris);

		if (normals) {
			vtkNew<vtkDoubleArray> nrm;
			nrm->SetName("normal");
			nrm->SetNumberOfComponents(3);
			if (*normals == NormalSource::PerFace) {
				nrm->SetNumberOfTuples(surf.F.rows());
				for (Eigen::Index i = 0; i < surf.F.rows(); ++i)
					nrm->SetTuple3(i, surf.FN(i, 0), surf.FN(i, 1), surf.FN(i, 2));
				poly->GetCellData()->SetNormals(nrm);
			} else {
				nrm->SetNumberOfTuples(surf.V.rows());
				for (Eigen::Index i = 0; i < surf.V.rows(); ++i)
					nrm->SetTuple3(i, surf.VN(i, 0), surf.VN(i, 1), surf.VN(i, 2));
				poly->GetPointData()->SetNormals(nrm);
			}
		}

		check_path(path);

		vtkNew<vtkXMLPolyDataWriter> writer;
		writer->SetFileName(path.c_str());
		writer->SetInputData(poly);
		writer->SetDataModeToBinary();
		writer->Write();
	}
}    // namespace dacti::io