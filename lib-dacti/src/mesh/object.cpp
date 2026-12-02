#include <deque>
#include <fstream>
#include <functional>
#include <igl/Hit.h>
#include <igl/barycentric_coordinates.h>
#include <igl/loop.h>
#include <igl/orient_outward.h>
#include <igl/orientable_patches.h>
#include <igl/per_edge_normals.h>
#include <igl/per_face_normals.h>
#include <igl/per_vertex_normals.h>
#include <igl/readSTL.h>
#include <igl/remove_duplicate_vertices.h>
#include <igl/signed_distance.h>
#include <igl/unique_edge_map.h>
#include <spdlog/spdlog.h>

#include "mesh/object.hpp"
#include "mesh/utils.hpp"

namespace dacti::mesh {

	// ----- tessellation: a raw 2-D shape to an extruded triangle surface ---------
	static constexpr scalar H_EXTRUDE     = 2.0;
	static constexpr scalar SAMPLE_ERR    = 1e-3;
	static constexpr scalar SAMPLE_TOL    = 1e-6;
	static constexpr int MIN_SAMPLE_LEVEL = 4;
	static constexpr int MAX_SAMPLE_LEVEL = 12;

	// adaptive sampling of a parametric curve
	static vector sample_curve(const geom::PCurve &curve,
	                           scalar t0, scalar t1) {
		struct Node {
			scalar a, length;
			int level;
			size_t left = 0, right = 0;
			Node(scalar a, scalar l, int lv) :
			    a(a), length(l), level(lv) {}
		};

		std::vector<Node> tree{Node{NAN, NAN, -1}};    // sentinel
		tree.emplace_back(0.5 * (t0 + t1), t1 - t0, 0);

		std::deque<size_t> work;
		work.push_front(1);

		while (!work.empty()) {
			size_t i = work.back();
			work.pop_back();
			scalar a0 = tree[i].a - 0.5 * tree[i].length;
			scalar a1 = tree[i].a + 0.5 * tree[i].length;

			constexpr int n = 100;

			Eigen::Vector2d tmin = Eigen::Vector2d::Constant(std::numeric_limits<scalar>::max());
			Eigen::Vector2d tmax = Eigen::Vector2d::Constant(std::numeric_limits<scalar>::lowest());

			for (int k = 0; k <= n; ++k) {
				scalar a           = a0 + (a1 - a0) * k / n;
				Eigen::Vector2d pn = curve(a - SAMPLE_TOL);
				Eigen::Vector2d pp = curve(a + SAMPLE_TOL);
				Eigen::Vector2d dp = (pp - pn).normalized();
				tmin               = tmin.cwiseMin(dp);
				tmax               = tmax.cwiseMax(dp);
			}
			scalar err = (tmax - tmin).norm();

			const bool needs_refine =
			    (err > SAMPLE_ERR && tree[i].level < MAX_SAMPLE_LEVEL) ||
			    (tree[i].level < MIN_SAMPLE_LEVEL);

			if (needs_refine) {
				tree[i].left  = tree.size();
				tree[i].right = tree.size() + 1;
				tree.emplace_back(tree[i].a - 0.25 * tree[i].length, 0.5 * tree[i].length, tree[i].level + 1);
				tree.emplace_back(tree[i].a + 0.25 * tree[i].length, 0.5 * tree[i].length, tree[i].level + 1);
				work.push_front(tree[i].left);
				work.push_front(tree[i].right);
			}
		}

		std::vector<scalar> samples;
		std::function<void(size_t)> collect = [&](size_t idx) {
			if (tree[idx].left && tree[idx].right) {
				collect(tree[idx].left);
				collect(tree[idx].right);
			} else {
				samples.push_back(tree[idx].a);
			}
		};
		if (!curve.is_closed()) samples.push_back(t0);
		collect(1);
		if (!curve.is_closed()) samples.push_back(t1);
		return samples;
	}

	// vertex/face emission for an extruded curve
	static void extrude_curve(const geom::PCurve &curve,
	                          const vector &points,
	                          Eigen::MatrixXd &V,
	                          Eigen::MatrixXi &F) {
		const scalar hz = 0.5 * H_EXTRUDE;
		const size_t NP = points.size();

		std::vector<Eigen::Vector3d> verts;
		verts.reserve(2 * NP);

		for (size_t i = 0; i < NP; ++i) {
			Eigen::Vector2d p = curve(points[i]);
			verts.emplace_back(p[0], p[1], -hz);
			verts.emplace_back(p[0], p[1], hz);
		}

		V = Eigen::Map<Eigen::MatrixXd>(reinterpret_cast<double *>(verts.data()),
		                                3,
		                                verts.size())
		        .transpose();

		// Side faces: each curve segment makes 2 triangles
		size_t n2d = NP;
		size_t n   = curve.is_closed() ? n2d : n2d - 1;
		F.resize(n * 2, 3);
		for (size_t i = 0; i < n; ++i) {
			size_t nx = (i + 1) % n2d;
			F.row(2 * i) << 2 * i, 2 * nx, 2 * i + 1;
			F.row(2 * i + 1) << 2 * nx, 2 * nx + 1, 2 * i + 1;
		}
	}

	static void extrude_polygon(const geom::Polygon &poly,
	                            Eigen::MatrixXd &V,
	                            Eigen::MatrixXi &F) {
		const scalar hz = 0.5 * H_EXTRUDE;
		const size_t M  = poly.vertices.rows();

		std::vector<Eigen::Vector3d> verts;
		verts.reserve(2 * M);
		for (size_t i = 0; i < M; ++i) {
			Eigen::Vector2d v2 = poly.vertices.row(i);
			verts.emplace_back(v2[0], v2[1], -hz);
			verts.emplace_back(v2[0], v2[1], hz);
		}
		V = Eigen::Map<Eigen::MatrixXd>(reinterpret_cast<double *>(verts.data()),
		                                3,
		                                verts.size())
		        .transpose();

		F.resize(M * 2, 3);
		for (size_t i = 0; i < M; ++i) {
			size_t nx = (i + 1) % M;
			F.row(2 * i) << 2 * i, 2 * nx, 2 * i + 1;
			F.row(2 * i + 1) << 2 * nx, 2 * nx + 1, 2 * i + 1;
		}
	}


	// ===== Object constructors ===================================================
	Object::Object(const geom::PCurve &curve, const Transform &t, bool normalize) :
	    t(t) {
		Eigen::MatrixXd V;
		Eigen::MatrixXi F;
		extrude_curve(curve, sample_curve(curve, curve.t0, curve.t1), V, F);
		_build_surface(std::move(V), std::move(F), true, normalize);
		_build_queries();
	}

	Object::Object(const geom::Polygon &poly, const Transform &t, bool normalize) :
	    t(t) {
		Eigen::MatrixXd V;
		Eigen::MatrixXi F;
		extrude_polygon(poly, V, F);
		_build_surface(std::move(V), std::move(F), false, normalize);
		_build_queries();
	}

	Object::Object(const std::string &stl_file, const Transform &t, bool normalize) :
	    t(t) {
		std::ifstream file(stl_file);
		if (!file.is_open())
			throw std::runtime_error("Cannot open STL file: " + stl_file);

		Eigen::MatrixXd V, N;
		Eigen::MatrixXi F;
		igl::readSTL(file, V, F, N);
		spdlog::info("Loaded STL file from {}", stl_file);

		_build_surface(std::move(V), std::move(F), false, normalize);
		_build_queries();
	}


	static void normalize_in_place(Eigen::MatrixXd &V, Transform &t) {
		Eigen::RowVector3d lo = V.colwise().minCoeff();
		Eigen::RowVector3d hi = V.colwise().maxCoeff();
		Eigen::RowVector3d c  = 0.5 * (lo + hi);

		scalar s  = (hi - lo).maxCoeff();
		t.factor /= s;
		for (int d = 0; d < 3; ++d)
			t.offset[d] -= c[d] * t.factor;
	}


	static void compute_normals(Object::Surface &surf) {
		igl::per_face_normals(surf.V, surf.F, surf.FN);
		igl::per_vertex_normals(surf.V,
		                        surf.F,
		                        igl::PerVertexNormalsWeightingType::PER_VERTEX_NORMALS_WEIGHTING_TYPE_ANGLE,
		                        surf.VN);
		Eigen::VectorXi emap_unused;
		igl::per_edge_normals(surf.V,
		                      surf.F,
		                      igl::PerEdgeNormalsWeightingType::PER_EDGE_NORMALS_WEIGHTING_TYPE_UNIFORM,
		                      surf.FN,
		                      surf.EN,
		                      surf.E,
		                      emap_unused);
		Eigen::MatrixXi E_unused;
		igl::unique_edge_map(surf.F, E_unused, surf.E, surf.EMAP);
	}

	static void orient_outwards(Eigen::MatrixXd &V, Eigen::MatrixXi &F) {
		Eigen::VectorXi C, I;
		Eigen::MatrixXi FF;
		igl::orientable_patches(F, C);
		igl::orient_outward(V, F, C, FF, I);
		F = std::move(FF);
		// igl::bfs_orient(F, FF, C);
		// F = std::move(FF);
	}


	void Object::_build_surface(Eigen::MatrixXd V,
	                            Eigen::MatrixXi F,
	                            bool is_smooth,
	                            bool normalize,
	                            bool deduplicate,
	                            bool subdivide,
	                            int subdiv_n,
	                            scalar dedup_eps) {
		if (normalize) {
			normalize_in_place(V, t);
			V *= t.factor;
		}
		V            = V * t.scale() * t.rotate().transpose();
		V.rowwise() += to_row3<3>(t.offset);

		if (deduplicate) {
			Eigen::MatrixXd Vd;
			Eigen::MatrixXi Fd;
			Eigen::VectorXi SVI, SVJ;
			igl::remove_duplicate_vertices(V, F, dedup_eps, Vd, SVI, SVJ, Fd);
			V = std::move(Vd);
			F = std::move(Fd);
		}

		std::vector<Eigen::MatrixXd> Vs;
		std::vector<Eigen::MatrixXi> Fs;

		surface.V = std::move(V);
		surface.F = std::move(F);

		if (subdivide) {
			Eigen::MatrixXd Vs2;
			Eigen::MatrixXi Fs2;
			igl::loop(surface.V, surface.F, Vs2, Fs2, subdiv_n);
			surface.V = std::move(Vs2);
			surface.F = std::move(Fs2);
		}

		orient_outwards(surface.V, surface.F);
		compute_normals(surface);

		// ----- the oriented bound ------------------------------------------------
		const Eigen::Matrix3d R     = t.rotate();
		const Eigen::RowVector3d o  = to_row3<3>(t.offset);
		const Eigen::MatrixXd boxed = (surface.V.rowwise() - o) * R;

		const Eigen::RowVector3d lo = boxed.colwise().minCoeff();
		const Eigen::RowVector3d hi = boxed.colwise().maxCoeff();
		for (int d = 0; d < 3; d++) {
			bounds.lo[d]    = lo[d];
			bounds.hi[d]    = hi[d];
			bounds.shift[d] = t.offset[d];
			for (int e = 0; e < 3; e++) bounds.rot[d][e] = R(d, e);
		}

		surface.is_smooth = is_smooth;
	}

	void Object::_build_queries() {
		queries.aabb = std::make_shared<igl::AABB<Eigen::MatrixXd, 3>>();
		queries.aabb->init(surface.V, surface.F);
		queries.fwnb = std::make_shared<igl::FastWindingNumberBVH>();

		igl::fast_winding_number(surface.V, surface.F, /*expansion order=*/8, *queries.fwnb);
	}

	template<int ND>
	scalar closest_point(const Object &obj,
	                     const vect<ND> &p,
	                     vect<ND> &closest, vect<ND> &normal) {
		Eigen::RowVector3d q = to_row3<ND>(p);

		int fid;
		Eigen::RowVector3d c;
		scalar d2 = obj.queries.aabb->squared_distance(obj.surface.V, obj.surface.F, q, fid, c);

		Eigen::RowVector3d A = obj.surface.V.row(obj.surface.F(fid, 0));
		Eigen::RowVector3d B = obj.surface.V.row(obj.surface.F(fid, 1));
		Eigen::RowVector3d C = obj.surface.V.row(obj.surface.F(fid, 2));
		Eigen::RowVector3d L;
		igl::barycentric_coordinates(c, A, B, C, L);

		Eigen::RowVector3d n_smooth = L[0] * obj.surface.VN.row(obj.surface.F(fid, 0)) +
		                              L[1] * obj.surface.VN.row(obj.surface.F(fid, 1)) +
		                              L[2] * obj.surface.VN.row(obj.surface.F(fid, 2));
		Eigen::RowVector3d n = obj.surface.is_smooth ? n_smooth
		                                             : Eigen::RowVector3d(obj.surface.FN.row(fid));

		for (int i = 0; i < ND; ++i) {
			closest[i] = c[i];
			normal[i]  = n[i];
		}
		return std::sqrt(d2);
	}

	template<int ND>
	scalar signed_distance(const Object &obj, const vect<ND> &p) {
		Eigen::RowVector3d q = to_row3<ND>(p);
		Eigen::RowVector3d S(1, 3);
		S = q;
		Eigen::VectorXd sd;
		Eigen::VectorXi fid;
		Eigen::MatrixXd cp, nrm;
		igl::signed_distance_fast_winding_number(
		    S,
		    obj.surface.V,
		    obj.surface.F,
		    *obj.queries.aabb,
		    *obj.queries.fwnb,
		    sd);
		return sd(0);
	}

	template<int ND>
	void signed_distance(const Object &obj, const std::vector<vect<ND>> &pts,
	                     std::vector<scalar> &out) {
		out.assign(pts.size(), MAX_VAL);
		if (pts.empty()) return;

		Eigen::MatrixXd S(static_cast<Eigen::Index>(pts.size()), 3);
		for (size_t i = 0; i < pts.size(); i++)
			S.row(static_cast<Eigen::Index>(i)) = to_row3<ND>(pts[i]);

		Eigen::VectorXd sd;
		igl::signed_distance_fast_winding_number(
		    S,
		    obj.surface.V,
		    obj.surface.F,
		    *obj.queries.aabb,
		    *obj.queries.fwnb,
		    sd);

		for (size_t i = 0; i < pts.size(); i++)
			out[i] = sd(static_cast<Eigen::Index>(i));
	}

	template<int ND>
	bool segment_intersect(const Object &obj,
	                       const vect<ND> &a_in,
	                       const vect<ND> &b_in,
	                       scalar &t,
	                       vect<ND> *normal) {
		Eigen::RowVector3d a   = to_row3<ND>(a_in);
		Eigen::RowVector3d b   = to_row3<ND>(b_in);
		Eigen::RowVector3d dir = b - a;
		const scalar length    = dir.norm();
		if (!(length > 0.0)) return false;

		// make sure igl's ray-triangle test doesn't miss segments that are one
		// fine cell long
		constexpr scalar RAY_LENGTH  = 1e6;
		dir                         *= RAY_LENGTH / length;

		igl::Hit<scalar> hit;
		/// TODO: could add embree intersector option
		if (!obj.queries.aabb->intersect_ray(obj.surface.V, obj.surface.F, a, dir, hit))
			return false;
		hit.t *= RAY_LENGTH / length;
		if (hit.t < 0.0 || hit.t > 1.0) return false;
		t = hit.t;
		if (normal) {
			const auto &F = obj.surface.F;
			const Eigen::RowVector3d n =
			    obj.surface.is_smooth
			        ? Eigen::RowVector3d((1.0 - hit.u - hit.v) * obj.surface.VN.row(F(hit.id, 0)) +
			                             hit.u * obj.surface.VN.row(F(hit.id, 1)) +
			                             hit.v * obj.surface.VN.row(F(hit.id, 2)))
			        : Eigen::RowVector3d(obj.surface.FN.row(hit.id));
			for (int i = 0; i < ND; ++i) (*normal)[i] = n[i];
		}
		return true;
	}

	template scalar closest_point<1>(const Object &, const vect<1> &, vect<1> &, vect<1> &);
	template scalar closest_point<2>(const Object &, const vect<2> &, vect<2> &, vect<2> &);
	template scalar closest_point<3>(const Object &, const vect<3> &, vect<3> &, vect<3> &);

	template scalar signed_distance<1>(const Object &, const vect<1> &);
	template scalar signed_distance<2>(const Object &, const vect<2> &);
	template scalar signed_distance<3>(const Object &, const vect<3> &);

	template void signed_distance<1>(const Object &, const std::vector<vect<1>> &, std::vector<scalar> &);
	template void signed_distance<2>(const Object &, const std::vector<vect<2>> &, std::vector<scalar> &);
	template void signed_distance<3>(const Object &, const std::vector<vect<3>> &, std::vector<scalar> &);

	template bool segment_intersect<1>(const Object &, const vect<1> &, const vect<1> &, scalar &, vect<1> *);
	template bool segment_intersect<2>(const Object &, const vect<2> &, const vect<2> &, scalar &, vect<2> *);
	template bool segment_intersect<3>(const Object &, const vect<3> &, const vect<3> &, scalar &, vect<3> *);
}    // namespace dacti::mesh