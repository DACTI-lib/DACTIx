#pragma once

#include "algebra.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <string>

namespace dacti::mesh::geom {
	// ----- line & polygons ------------
	struct Polygon {
		Eigen::MatrixXd vertices;

		Polygon(const std::vector<vect<2>> &v) {
			const int N = v.size();
			vertices.resize(N, 2);
			for (int i = 0; i < N; i++)
				vertices.row(i) << v[i][0], v[i][1];
		}

	protected:
		Polygon() = default;
	};

	struct Line : public Polygon {
		explicit Line(scalar l) {
			// Direct assignment is clear and handles resizing automatically
			vertices.resize(2, 2);
			vertices << -l / 2, 0, l / 2, 0;
		}
	};

	struct Diamond : public Polygon {
		Diamond(scalar w, scalar h) {
			vertices.resize(4, 2);
			vertices << 0, h / 2, w / 2, 0, 0, -h / 2, -w / 2, 0;
		}
	};

	// ----- parametric curve -----------
	struct PCurve {
		scalar t0 = 0.0;
		scalar t1 = 0.0;

		virtual Eigen::Vector2d operator()(scalar a) const = 0;
		virtual bool is_closed() const                     = 0;
		virtual ~PCurve()                                  = default;
	};

	struct Ellipse : public PCurve {
		scalar a, b;
		Ellipse(scalar a, scalar b) :
		    a(a), b(b) {
			t0 = 0.0;
			t1 = 2.0 * PI;
		}
		Eigen::Vector2d operator()(scalar t) const override {
			return Eigen::Vector2d(a * std::cos(t), b * std::sin(t));
		}
		bool is_closed() const override { return true; }
	};

	struct Circle : public PCurve {
		scalar r;
		Circle(scalar r) :
		    r(r) {
			t0 = 0.0;
			t1 = 2.0 * PI;
		}
		Eigen::Vector2d operator()(scalar t) const override {
			return Eigen::Vector2d(r * std::cos(t), r * std::sin(t));
		}
		bool is_closed() const override { return true; }
	};

	struct NACA4 : public PCurve {
		scalar m, p, t;
		NACA4(std::string digits) {
			int d1  = digits[0] - '0';
			int d2  = digits[1] - '0';
			int d34 = std::stoi(digits.substr(2, 2));
			m       = d1 / 100.0;
			p       = d2 / 10.0;
			t       = d34 / 100.0;
			t0      = -1.0;
			t1      = 1.0;
		}
		Eigen::Vector2d operator()(scalar x) const override {
			scalar sgn  = (x >= 0) ? 1.0 : -1.0;
			x          *= sgn;
			auto yt     = [this](scalar x) {
        return 5 * t * (0.2969 * std::sqrt(x) - 0.1260 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1036 * x * x * x * x);
			};
			auto yc = [this](scalar x) {
				if (x < p) return m * (2 * p * x - x * x) / (p * p);
				else
					return m * (1 - 2 * p + 2 * p * x - x * x) / ((1 - p) * (1 - p));
			};
			auto dyc_dx = [this](scalar x) {
				if (x < p) return 2 * m * (p - x) / (p * p);
				else
					return 2 * m * (p - x) / ((1 - p) * (1 - p));
			};
			scalar theta = std::atan(dyc_dx(x));
			scalar y_c   = yc(x);
			scalar y_t   = yt(x);
			return Eigen::Vector2d(x - sgn * y_t * std::sin(theta) - 0.5,
			                       y_c + sgn * y_t * std::cos(theta));
		}
		bool is_closed() const override { return false; }
	};
}    // namespace dacti::mesh::geom