package vector

import (
	"errors"
	"math"
)

var (
	errorUnmatchingDimensions = errors.New("Input vectors have different dimensions")
	errorZeroVector           = errors.New("Input vector is null")
)

type Vector []float64

func (v Vector) Dim() int {
	return len(v)
}

func Add(u, v Vector) (Vector, error) {
	dim := u.Dim()
	if dim != v.Dim() {
		return nil, errorUnmatchingDimensions
	}

	new := make([]float64, dim)
	for i := range u {
		new[i] = u[i] + v[i]
	}

	return new, nil
}

func Sub(u, v Vector) (Vector, error) {
	dim := u.Dim()
	if dim != v.Dim() {
		return nil, errorUnmatchingDimensions
	}

	new := make([]float64, dim)
	for i := range u {
		new[i] = u[i] - v[i]
	}

	return new, nil
}

func Mul(u, v Vector) (Vector, error) {
	dim := u.Dim()
	if dim != v.Dim() {
		return nil, errorUnmatchingDimensions
	}

	new := make([]float64, dim)
	for i := range u {
		new[i] = u[i] * v[i]
	}

	return new, nil
}

func ScalarMul(u Vector, value float64) Vector {
	new := make([]float64, u.Dim())
	for i := range u {
		new[i] = new[i] * value
	}

	return new
}

func Dot(u, v Vector) (float64, error) {
	dim := u.Dim()
	if dim != v.Dim() {
		return 0.0, errorUnmatchingDimensions
	}

	res := 0.0
	for i := range u {
		res += u[i] * v[i]
	}

	return res, nil
}

func Magnitude(u Vector) float64 {
	return math.Sqrt(Magnitude2(u))
}

func Magnitude2(u Vector) float64 {
	res := 0.0
	for i := range u {
		res += u[i] * u[i]
	}

	return res
}

func Normalized(u Vector) (Vector, error) {
	if Magnitude2(u) == 0 {
		return nil, errorZeroVector
	}

	return ScalarMul(u, 1/Magnitude(u)), nil
}
