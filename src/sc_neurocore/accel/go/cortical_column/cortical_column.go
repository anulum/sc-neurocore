// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Go cgo acceleration for network/cortical_column

// Package main exports the sum of sparse matrix-vector products that moves a cortical column
// through a C shared library.
package main

/*
#include <stdint.h>
*/
import "C"

import (
	"sync"
	"unsafe"

	"github.com/anulum/sc-neurocore/accel/internal/buffers"
)

// CHUNK_SIZE is the number of matrix rows that one goroutine works on.
const CHUNK_SIZE = 512

// py_parallel_csr_multi_spmv_add_c adds the products of all blocks to y and returns 0. It returns 1
// and leaves y as it was for a negative size or a NULL address, also one inside the address tables.
//
//export py_parallel_csr_multi_spmv_add_c
func py_parallel_csr_multi_spmv_add_c(
	n_blocks int32,
	n_rows int32,
	indptr_ptrs **int32,
	indices_ptrs **int32,
	data_ptrs **float64,
	x_ptrs **float64,
	x_lens *int32,
	y_ptr *float64,
) C.int {
	blocks := int(n_blocks)
	rows := int(n_rows)

	if blocks < 0 || rows < 0 {
		return 1
	}
	if blocks == 0 || rows == 0 {
		return 0
	}
	if buffers.Unusable(blocks, unsafe.Pointer(indptr_ptrs), unsafe.Pointer(indices_ptrs), unsafe.Pointer(data_ptrs),
		unsafe.Pointer(x_ptrs), unsafe.Pointer(x_lens)) ||
		buffers.Unusable(rows, unsafe.Pointer(y_ptr)) {
		return 1
	}

	// Unpack the C pointer arrays into slice of pointers
	indptrs := unsafe.Slice(indptr_ptrs, blocks)
	indices := unsafe.Slice(indices_ptrs, blocks)
	datas := unsafe.Slice(data_ptrs, blocks)
	xs := unsafe.Slice(x_ptrs, blocks)
	xlens := unsafe.Slice(x_lens, blocks)

	for b := 0; b < blocks; b++ {
		if indptrs[b] == nil || buffers.Unusable(int(xlens[b]), unsafe.Pointer(xs[b])) {
			return 1
		}
		entries := int(unsafe.Slice(indptrs[b], rows+1)[rows])
		if buffers.Unusable(entries, unsafe.Pointer(indices[b]), unsafe.Pointer(datas[b])) {
			return 1
		}
	}

	y := unsafe.Slice(y_ptr, rows)

	var wg sync.WaitGroup

	// Parallel iteration over row chunks
	for chunkStart := 0; chunkStart < rows; chunkStart += CHUNK_SIZE {
		wg.Add(1)

		chunkEnd := chunkStart + CHUNK_SIZE
		if chunkEnd > rows {
			chunkEnd = rows
		}

		go func(startRow, endRow int) {
			defer wg.Done()

			// Pre-slice x-blocks so we don't do it in the inner loop
			xB := make([][]float64, blocks)
			for b := 0; b < blocks; b++ {
				xB[b] = unsafe.Slice(xs[b], int(xlens[b]))
			}

			// indptr arrays always have length rows + 1
			indptrB := make([][]int32, blocks)
			for b := 0; b < blocks; b++ {
				indptrB[b] = unsafe.Slice(indptrs[b], rows+1)
			}

			for r := startRow; r < endRow; r++ {
				var sum float64 = 0.0

				for b := 0; b < blocks; b++ {
					startIdx := int(indptrB[b][r])
					endIdx := int(indptrB[b][r+1])

					if startIdx == endIdx {
						continue // skip zero nnz row for this block
					}

					// We only strictly know the bounds up to endIdx
					indicesBlock := unsafe.Slice(indices[b], endIdx)
					dataBlock := unsafe.Slice(datas[b], endIdx)
					xBlock := xB[b]

					for k := startIdx; k < endIdx; k++ {
						col := int(indicesBlock[k])
						sum += dataBlock[k] * xBlock[col]
					}
				}
				y[r] += sum
			}
		}(chunkStart, chunkEnd)
	}

	wg.Wait()
	return 0
}

func main() {}
