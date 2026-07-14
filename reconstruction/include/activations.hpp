#pragma once

#include <cmath>

namespace ImagePlayground {

inline double relu_act(double x) { return x > 0 ? x : 0.0; }
inline double relu_grad(double x) { return x > 0 ? 1.0 : 0.0; }

inline double sigmoid_act(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double sigmoid_grad(double x) {
	double s = 1.0 / (1.0 + std::exp(-x));
	return s * (1.0 - s);
}

inline double sin_act(double x) { return std::sin(x); }
inline double sin_grad(double x) { return std::cos(x); }

inline double tanh_act(double x) { return std::tanh(x); }
inline double tanh_grad(double x) { return 1.0 / (std::cosh(x) * std::cosh(x)); }

} // namespace ImagePlayground