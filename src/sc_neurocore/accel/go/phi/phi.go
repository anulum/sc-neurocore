// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Go Phi* backend (parity with analysis/phi_estimation.py)

// Package main exposes a C-ABI shared library
// (`go build -buildmode=c-shared -o libphi.so`) that the Python dispatcher loads
// via ctypes. phi_star_c computes the integrated information of a time series
// (Barrett & Seth 2011) under the Gaussian assumption: mutual information is a
// difference of covariance log-determinants taken from Cholesky factors. The
// dispatcher checks the data and turns a result of NaN into a refusal.
package main

/*
#include <stdint.h>
*/
import "C"

import (
	"math"
	"unsafe"

	"github.com/anulum/sc-neurocore/accel/internal/buffers"
)

// cholesky returns the lower Cholesky factor L (row-major) of the SPD matrix a,
// and false on a non-positive pivot.
func cholesky(a []float64, n int) ([]float64, bool) {
	l := make([]float64, n*n)
	for j := 0; j < n; j++ {
		d := a[j*n+j]
		for k := 0; k < j; k++ {
			d -= l[j*n+k] * l[j*n+k]
		}
		if d <= 0 {
			return nil, false
		}
		ljj := math.Sqrt(d)
		l[j*n+j] = ljj
		inv := 1.0 / ljj
		for i := j + 1; i < n; i++ {
			s := a[i*n+j]
			for k := 0; k < j; k++ {
				s -= l[i*n+k] * l[j*n+k]
			}
			l[i*n+j] = s * inv
		}
	}
	return l, true
}

// logdetSpd returns log|A| = 2 sum log L_ii, NaN unless A is positive definite.
func logdetSpd(cov []float64, n int) float64 {
	l, ok := cholesky(cov, n)
	if !ok {
		return math.NaN()
	}
	s := 0.0
	for i := 0; i < n; i++ {
		s += math.Log(l[i*n+i])
	}
	return 2.0 * s
}

// covariance returns the unbiased (ddof=1) row covariance of data (nRows x nCols)
// with eps jitter on the diagonal, row-major (nRows x nRows).
func covariance(data []float64, nRows, nCols int, eps float64) []float64 {
	means := make([]float64, nRows)
	for i := 0; i < nRows; i++ {
		s := 0.0
		for t := 0; t < nCols; t++ {
			s += data[i*nCols+t]
		}
		means[i] = s / float64(nCols)
	}
	denom := math.Max(float64(nCols-1), 1.0)
	cov := make([]float64, nRows*nRows)
	for i := 0; i < nRows; i++ {
		for j := 0; j <= i; j++ {
			dot := 0.0
			for t := 0; t < nCols; t++ {
				dot += data[i*nCols+t] * data[j*nCols+t]
			}
			v := (dot - float64(nCols)*means[i]*means[j]) / denom
			cov[i*nRows+j] = v
			cov[j*nRows+i] = v
		}
		cov[i*nRows+i] += eps
	}
	return cov
}

// blockLogdet returns the log-determinant of the rows and columns in rows of cov (n x n).
func blockLogdet(cov []float64, n int, rows []int) float64 {
	m := len(rows)
	block := make([]float64, m*m)
	for i, r := range rows {
		for j, c := range rows {
			block[i*m+j] = cov[r*n+c]
		}
	}
	return logdetSpd(block, m)
}

// information returns the Gaussian mutual information between the past and the
// present of the channels in part; lagged is the covariance (2n x 2n) of all
// pasts followed by all presents.
func information(lagged []float64, n int, part []int) float64 {
	present := make([]int, len(part))
	for i, c := range part {
		present[i] = c + n
	}
	both := append(append([]int{}, part...), present...)
	return 0.5 * (blockLogdet(lagged, 2*n, part) + blockLogdet(lagged, 2*n, present) -
		blockLogdet(lagged, 2*n, both))
}

// entropy returns the differential entropy of a Gaussian with the covariance of
// the channels in part.
func entropy(own []float64, n int, part []int) float64 {
	return 0.5 * (float64(len(part))*math.Log(2*math.Pi*math.E) + blockLogdet(own, n, part))
}

// phiStar returns phi of the cut with the smallest phi / K for a flat row-major
// (n x tLen) matrix, and NaN where a part has no entropy above zero.
func phiStar(data []float64, n, tLen, tau int) float64 {
	if n < 2 || 2*tau >= tLen {
		return 0.0
	}
	const eps = 1e-10
	tp := tLen - tau
	rows := make([]float64, 2*n*tp)
	channels := make([]int, n)
	for i := 0; i < n; i++ {
		channels[i] = i
		copy(rows[i*tp:(i+1)*tp], data[i*tLen:i*tLen+tp])
		copy(rows[(n+i)*tp:(n+i+1)*tp], data[i*tLen+tau:(i+1)*tLen])
	}
	lagged := covariance(rows, 2*n, tp, eps)
	own := covariance(data, n, tLen, eps)
	whole := information(lagged, n, channels)

	smallest, weakest := math.Inf(1), 0.0
	for cut := uint64(1); cut < uint64(1)<<(n-1); cut++ {
		// Bit c-1 of the cut puts channel c into the second part; channel 0 stays in the first.
		var parts [2][]int
		for _, c := range channels {
			side := (2 * cut >> c) & 1
			parts[side] = append(parts[side], c)
		}
		phi := whole - information(lagged, n, parts[0]) - information(lagged, n, parts[1])
		// Two channels have a single cut, which needs no scale.
		scale := 1.0
		if n > 2 {
			scale = math.Min(entropy(own, n, parts[0]), entropy(own, n, parts[1]))
		}
		if math.IsNaN(phi) || math.IsNaN(scale) || scale <= 0 {
			return math.NaN()
		}
		if phi/scale < smallest {
			smallest, weakest = phi/scale, phi
		}
	}
	return math.Max(0.0, weakest)
}

// phi_star_c returns the integrated information of the channels, 0 for an empty recording and NaN for a
// negative size, a negative lag or a NULL address.
//
//export phi_star_c
func phi_star_c(dataPtr *C.double, nChannels, nTimesteps, tau C.int) C.double {
	n := int(nChannels)
	tLen := int(nTimesteps)
	tu := int(tau)
	if tu < 0 {
		return C.double(math.NaN())
	}
	if n == 0 || tLen == 0 {
		return C.double(0.0)
	}
	if buffers.Unusable(buffers.Count(n, tLen), unsafe.Pointer(dataPtr)) {
		return C.double(math.NaN())
	}
	data := unsafe.Slice((*float64)(unsafe.Pointer(dataPtr)), n*tLen)
	return C.double(phiStar(data, n, tLen, tu))
}

func main() {} // required for c-shared
