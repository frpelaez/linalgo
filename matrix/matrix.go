package matrix

import (
	"errors"
	"math/rand"

	"github.com/frpelaez/linalgo/vector"
)

var (
	errorVectorsWithDifferentDimensions = errors.New("Input vectors have different dimensions")
	errorEmptyVectorSlice               = errors.New("Input vector slice is empty")
	errorInvalidMultiplication          = errors.New("Input matrices cannot be multiplied")
	errorDifferentShape                 = errors.New("Input matrices have different shape")
	errorMatrixVectorShapeRow           = errors.New("Input vector dimension must be the same as Matrix.Rows()")
	errorMatrixVectorShapeCol           = errors.New("Input vector dimension must be the same as Matrix.Cols()")
	errorInvalidBroadcastDimensions     = errors.New("Bradcasting needs the seconds vector to have either 1 row or 1 column")
)

type Matrix [][]float64

// TODO: add doc comments
// TODO: add function for determinant
// TODO: add function for inverse

func (m Matrix) Rows() int {
	return len(m)
}

func (m Matrix) Cols() int {
	if m.Rows() == 0 {
		return 0
	}

	return len(m[0])
}

func (m Matrix) Shape() (int, int) {
	return m.Rows(), m.Cols()
}

func (m Matrix) Copy() Matrix {
	rows, cols := m.Shape()
	data := New(rows, cols)
	for i := range rows {
		for j := range cols {
			data[i][j] = m[i][j]
		}
	}

	return data
}

func (m Matrix) Apply(fn func(float64) float64) Matrix {
	rows, cols := m.Shape()
	data := New(rows, cols)
	for i := range rows {
		for j := range cols {
			data[i][j] = fn(m[i][j])
		}
	}

	return data
}

func New(rows, cols int) Matrix {
	data := make([][]float64, rows)
	for i := range data {
		data[i] = make([]float64, cols)
	}

	return data
}

func NewRandom(rows, cols int) Matrix {
	data := New(rows, cols)
	for i := range rows {
		for j := range cols {
			data[i][j] = 2*rand.Float64() - 1.0
		}
	}

	return data
}

func FromVectorsRows(vectors ...vector.Vector) (Matrix, error) {
	rows := len(vectors)
	if rows < 1 {
		return nil, errorEmptyVectorSlice
	}
	cols := len(vectors[0])

	data := New(rows, cols)
	for i := range rows {
		if len(vectors[i]) != cols {
			return nil, errorVectorsWithDifferentDimensions
		}

		for j := range cols {
			data[i][j] = vectors[i][j]
		}
	}

	return data, nil
}

func FromVectorsCols(vectors ...vector.Vector) (Matrix, error) {
	cols := len(vectors)
	if cols < 1 {
		return nil, errorEmptyVectorSlice
	}
	rows := len(vectors[0])

	data := New(rows, cols)
	for i := range rows {
		if len(vectors[i]) != rows {
			return nil, errorVectorsWithDifferentDimensions
		}

		for j := range cols {
			data[i][j] = vectors[i][j]
		}
	}

	return data, nil
}

func Mul(u, v Matrix) (Matrix, error) {
	if u.Cols() != v.Rows() {
		return nil, errorInvalidMultiplication
	}

	rows, cols := u.Rows(), v.Cols()
	data := New(rows, cols)
	for i := range rows {
		for j := range cols {
			for k := range u.Cols() {
				data[i][j] += u[i][k] * v[k][j]
			}
		}
	}

	return data, nil
}

func ScalarMul(u Matrix, value float64) Matrix {
	rows, cols := u.Shape()
	data := New(rows, cols)
	for i := range rows {
		for j := range cols {
			data[i][j] = u[i][j] * value
		}
	}

	return data
}

func Add(u, v Matrix) (Matrix, error) {
	rows, cols := u.Shape()
	if rows != v.Rows() || cols != v.Cols() {
		return nil, errorDifferentShape
	}

	data := New(rows, cols)
	for i := range rows {
		for j := range cols {
			data[i][j] = u[i][j] + v[i][j]
		}
	}

	return data, nil
}

func AddVectorRows(u Matrix, v vector.Vector) (Matrix, error) {
	rows, cols := u.Shape()
	if cols != v.Dim() {
		return nil, errorMatrixVectorShapeRow
	}

	data := New(rows, cols)
	for i := range rows {
		for j := range cols {
			data[i][j] = u[i][j] + v[j]
		}
	}

	return data, nil
}

func AddVectorCols(u Matrix, v vector.Vector) (Matrix, error) {
	rows, cols := u.Shape()
	if rows != v.Dim() {
		return nil, errorMatrixVectorShapeCol
	}

	data := New(rows, cols)
	for i := range rows {
		for j := range cols {
			data[i][j] = u[i][j] + v[i]
		}
	}

	return data, nil
}

func AddMatrixBroadCols(u, v Matrix) (Matrix, error) {
	rows, _ := u.Shape()

	if v.Rows() != 1 && v.Cols() != 1 {
		return nil, errorInvalidBroadcastDimensions
	}

	if rows == v.Rows() {
		return AddVectorCols(u, Transpose(v)[0])
	} else if rows == v.Cols() {
		return AddVectorCols(u, v[0])
	} else {
		return nil, errorDifferentShape
	}
}

func Sub(u, v Matrix) (Matrix, error) {
	rows, cols := u.Shape()
	if rows != v.Rows() || cols != v.Cols() {
		return nil, errorDifferentShape
	}

	data := New(rows, cols)
	for i := range rows {
		for j := range cols {
			data[i][j] = u[i][j] - v[i][j]
		}
	}

	return data, nil
}

func SubVectorRows(u Matrix, v vector.Vector) (Matrix, error) {
	rows, cols := u.Shape()
	if cols != v.Dim() {
		return nil, errorMatrixVectorShapeRow
	}

	data := New(rows, cols)
	for i := range rows {
		for j := range cols {
			data[i][j] = u[i][j] - v[j]
		}
	}

	return data, nil
}

func SubVectorCols(u Matrix, v vector.Vector) (Matrix, error) {
	rows, cols := u.Shape()
	if rows != v.Dim() {
		return nil, errorMatrixVectorShapeCol
	}

	data := New(rows, cols)
	for i := range rows {
		for j := range cols {
			data[i][j] = u[i][j] + v[i]
		}
	}

	return data, nil
}

func SubMatrixBroadCols(u, v Matrix) (Matrix, error) {
	rows, _ := u.Shape()

	if v.Rows() != 1 && v.Cols() != 1 {
		return nil, errorInvalidBroadcastDimensions
	}

	if rows == v.Rows() {
		return SubVectorCols(u, Transpose(v)[0])
	} else if rows == v.Cols() {
		return SubVectorCols(u, v[0])
	} else {
		return nil, errorDifferentShape
	}
}

func Transpose(u Matrix) Matrix {
	rows, cols := u.Shape()
	data := New(cols, rows)
	for i := range cols {
		for j := range rows {
			data[i][j] = u[j][i]
		}
	}

	return data
}
