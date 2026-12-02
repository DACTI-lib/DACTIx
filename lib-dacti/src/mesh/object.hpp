#pragma once

#include <igl/AABB.h>
#include <igl/fast_winding_number.h>    // for FastWindingNumberBVH
#include <string>

#include "mesh/geometry.hpp"
#include "mesh/utils.hpp"

namespace dacti::mesh {
	// ----- how far from a surface a cell can be and still be affected by it ------
	// In units of the cell's own size. Must exceed the 2:1 neighbor-center reach
	// (< 1.66 h in 3D), so a cell past it owns no face on the surface.
	// -----------------------------------------------------------------------------
	inline constexpr scalar SURFACE_BAND = 2.0;

	// within this many finest cells of a body's surface a cell is never merged,
	// only split, so its cached surface answers (Mesh::SurfaceCache) stay valid
	inline constexpr scalar BODY_ZONE = 2.0;

	// ----- placement of an object: scale, then rotate, then shift ---------------
	// e.g. mesh::Object(geom::Circle(r), {.offset = {x_c, y_c, 0.0}})
	// -----------------------------------------------------------------------------
	struct Transform {
		vect<3> offset{};                    // world position of the shape's origin
		vect<3> angles{};                    // degrees, about x, y, z
		vect<3> scales = {1.0, 1.0, 1.0};    // per axis
		scalar factor  = 1.0;                // set by normalize

		Eigen::Matrix3d rotate() const {
			return (Eigen::AngleAxisd(angles[0] * PI / 180.0, Eigen::Vector3d::UnitX()) *
			        Eigen::AngleAxisd(angles[1] * PI / 180.0, Eigen::Vector3d::UnitY()) *
			        Eigen::AngleAxisd(angles[2] * PI / 180.0, Eigen::Vector3d::UnitZ()))
			    .toRotationMatrix();
		}
		Eigen::Matrix3d scale() const { return to_vec3(scales).asDiagonal(); }
	};

	// ----- oriented bounding box: cheap pre-filter for sdf queries --------------
	// A point is shifted by `shift`, rotated into the box frame by `rot`, and
	// measured against [lo, hi] there.
	// -----------------------------------------------------------------------------
	struct OrientedBox {
		vect<3> lo{}, hi{};    // in the box frame
		vect<3> shift{};       // world offset removed first
		std::array<vect<3>, 3> rot{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};

		// squared distance from p to the box, zero inside
		template<int ND>
		scalar distance2(const vect<ND> &p) const noexcept {
			vect<3> w{};
			for (int d = 0; d < 3; d++)
				w[d] = ((d < ND) ? p[d] : scalar{0}) - shift[d];

			scalar d2 = 0.0;
			for (int d = 0; d < 3; d++) {
				const scalar u  = w[0] * rot[0][d] + w[1] * rot[1][d] + w[2] * rot[2][d];
				const scalar e  = std::max({lo[d] - u, scalar{0}, u - hi[d]});
				d2             += e * e;
			}
			return d2;
		}

		// whether the segment a-b touches the box (slab test in the box frame)
		template<int ND>
		bool meets_segment(const vect<ND> &a, const vect<ND> &b) const noexcept {
			scalar t0 = 0.0, t1 = 1.0;
			for (int d = 0; d < 3; d++) {
				scalar ua = 0.0, ub = 0.0;
				for (int k = 0; k < 3; k++) {
					ua += (((k < ND) ? a[k] : scalar{0}) - shift[k]) * rot[k][d];
					ub += (((k < ND) ? b[k] : scalar{0}) - shift[k]) * rot[k][d];
				}
				const scalar du = ub - ua;
				if (du == 0.0) {
					if (ua < lo[d] || ua > hi[d]) return false;
					continue;
				}
				const scalar ta = (lo[d] - ua) / du, tb = (hi[d] - ua) / du;
				t0 = std::max(t0, std::min(ta, tb));
				t1 = std::min(t1, std::max(ta, tb));
				if (t0 > t1) return false;
			}
			return true;
		}
	};

	struct Object {
		struct Surface {
			Eigen::MatrixXd V;
			Eigen::MatrixXi F;
			Eigen::MatrixXd FN;    // per-face normals
			Eigen::MatrixXd VN;    // per-vertex normals (angle-weighted)
			Eigen::MatrixXd EN;    // per-edge normals
			Eigen::MatrixXi E;     // unique edges
			Eigen::VectorXi EMAP;
			bool is_smooth = false;
		} surface;

		struct Queries {
			std::shared_ptr<igl::AABB<Eigen::MatrixXd, 3>> aabb;
			std::shared_ptr<igl::FastWindingNumberBVH> fwnb;
		} queries;

		OrientedBox bounds;    // around the placed surface
		Transform t;

		// ----- object type: "solid" / "droplet" / "bubble" -----------------------
		std::string type = "solid";

		// ----- constructors: a raw shape, placed by a transform ------------------
		// 2-D shapes are extruded along z.
		// normalize scales the shape to unit size about its center before transform
		// -------------------------------------------------------------------------
		Object(const geom::PCurve &curve,
		       const Transform &t = {}, bool normalize = false);
		Object(const geom::Polygon &poly,
		       const Transform &t = {}, bool normalize = false);
		Object(const std::string &stl_file,
		       const Transform &t = {}, bool normalize = false);

		bool has_bc() const { return type == "solid"; }

	private:
		void _build_surface(Eigen::MatrixXd V,
		                    Eigen::MatrixXi F,
		                    bool is_smooth,
		                    bool normalize   = false,
		                    bool deduplicate = true,
		                    bool subdivide   = false,
		                    int subdiv_n     = 3,
		                    scalar dedup_eps = 1e-12);
		void _build_queries();
	};

	// ---------------- query helpers ----------------------------------------------
	template<int ND>
	scalar closest_point(const Object &o,
	                     const vect<ND> &p,
	                     vect<ND> &closest,
	                     vect<ND> &normal);

	// single-point query
	template<int ND>
	scalar signed_distance(const Object &o,
	                       const vect<ND> &p);

	// batched points query
	template<int ND>
	void signed_distance(const Object &o,
	                     const std::vector<vect<ND>> &pts,
	                     std::vector<scalar> &out);

	template<int ND>
	bool segment_intersect(const Object &o,
	                       const vect<ND> &a,
	                       const vect<ND> &b,
	                       scalar &t,
	                       vect<ND> *normal = nullptr);    // of the surface where the segment first meets it
}    // namespace dacti::mesh