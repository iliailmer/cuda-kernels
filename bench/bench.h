#pragma once

#include "../ops/ops.h"
#include <string>

void display_matrix(Matrix m);
void report(const std::string &label, double ms);

void fill_constant(Matrix &m, float value);

// Element-wise compare. Prints up to 10 mismatches with (linear index,
// expected, actual). Returns true iff all elements within eps.
bool verify(const Matrix &expected, const Matrix &actual, float eps = 1e-3f);
