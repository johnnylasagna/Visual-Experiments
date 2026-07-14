#pragma once

#include "types.hpp"

#include <random>

namespace ImagePlayground {

class RandomGenerator {
  public:
	RandomGenerator() {
		gen_ = std::mt19937(rd_());
		distribution_ = std::uniform_real_distribution<Value>(-1, 1);
	}

	Value generate() { return distribution_(gen_); }

  private:
	std::random_device rd_;
	std::mt19937 gen_;
	std::uniform_real_distribution<Value> distribution_;
};

}