#pragma once

#include <vector>
#include <functional>

namespace ImagePlayground {

using Value = double;
using Vector = std::vector<Value>;
using Matrix = std::vector<Vector>;
using Activation = std::function<Value(double)>;

struct EncodedData {
	Vector input;
	Vector target;
};

using TrainingData = std::vector<ImagePlayground::EncodedData>;
using ModelData = std::vector<std::pair<std::vector<int>, ImagePlayground::EncodedData>>;

}
