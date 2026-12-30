package mlow

import (
	"math"
	"testing"
)

func celpSineVec(n int, f, a float32) []float32 {
	v := make([]float32, n)
	for i := 0; i < n; i++ {
		v[i] = float32(math.Sin(float64(float32(i)*f))) * a
	}
	return v
}

func TestCelpGetMaxiK(t *testing.T) {
	for _, n := range []int{5, smplMaxSfLen + 3} {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(i)
		}
		var idx [3]int32
		celpGetMaxiK(x, idx[:], n, len(idx))
		if idx != [3]int32{int32(n - 1), int32(n - 2), int32(n - 3)} {
			t.Fatalf("n=%d: idx=%v", n, idx)
		}
	}
}

func TestCelpGetMaxiKOrder(t *testing.T) {
	cases := []struct {
		x    []float32
		k    int
		want []int32
	}{
		{[]float32{2, 3, 3, 1}, 4, []int32{1, 2, 0, 3}},
		{[]float32{2, 3, 3, 1}, 6, []int32{1, 2, 0, 3, 0, 0}},
		{[]float32{1, float32(math.NaN()), 2}, 3, []int32{2, 0, 1}},
		{[]float32{1, 3, 2}, 1, []int32{1}},
		{[]float32{}, 2, []int32{0, 0}},
	}
	for ci, tc := range cases {
		idx := make([]int32, tc.k)
		celpGetMaxiK(tc.x, idx, len(tc.x), tc.k)
		for i := range tc.want {
			if idx[i] != tc.want[i] {
				t.Fatalf("case %d idx=%d: got %v want %v", ci, i, idx, tc.want)
			}
		}
	}
}

func TestCelpQ(t *testing.T) {
	for _, l := range []int{0, 1, 2, 3, 4, 7, 8, 9, 31, 80} {
		num := make([]float32, l)
		den := make([]float32, l)
		for i := range num {
			num[i] = float32(math.Sin(float64(i*3+1))) * 1.7
			den[i] = float32(i%11+1)*0.05 + 0.01
		}
		got := make([]float32, l)
		want := make([]float32, l)
		celpQ(num, den, l, got)
		for i := 0; i < l; i++ {
			want[i] = (num[i] * num[i]) / den[i]
		}
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("l=%d idx=%d: got %v want %v", l, i, got[i], want[i])
			}
		}
	}
}

func celpAddPulseReference(e *CelpEncoder, sc *fcbSearchScratch, fcbIdxIn int, dAbs, dSign []float32, numsurv, idx int, lag int32, pitchSharp float32) {
	fcbSubfrlen := e.fcbSubfrlen
	percRespLen := e.percRespLen

	fcbPosNew := sc.fcbs[fcbIdxIn].posNew
	fcbSignNew := sc.fcbs[fcbIdxIn].signNew
	fcbNPulses := sc.fcbs[fcbIdxIn].nPulses
	fcbStateIdx := sc.fcbs[fcbIdxIn].fcbStateIdx
	fcbSgntrBase := sc.fcbs[fcbIdxIn].sgntr

	ri := sc.readIdx
	wi := sc.writeIdx

	src := &sc.fcbStates[ri][fcbStateIdx]
	dst := &sc.fcbStates[wi][idx]

	add := dAbs[fcbPosNew]
	numDst := dst.num[:fcbSubfrlen]
	numSrc := src.num[:fcbSubfrlen]
	for i := range numSrc {
		numDst[i] = numSrc[i] + add
	}
	denDst := dst.den[:fcbSubfrlen]
	denSrc := src.den[:fcbSubfrlen]

	if pitchSharp == 0.0 {
		nz0, nz1 := celpNonZeroRange(fcbPosNew, percRespLen, fcbSubfrlen)
		colOff := celpPhiColOffset(fcbPosNew)
		var dDen float32
		pulses := int(fcbNPulses)
		pulsePos := src.pulsePositions[:pulses]
		pulseSgn := src.pulseSigns[:pulses]
		for i := range pulsePos {
			dDen += e.phiFlip[int(colOff+pulsePos[i])] * pulseSgn[i]
		}
		dDen *= 2.0 * fcbSignNew
		dDen += e.phiFlip[int(colOff+fcbPosNew)]
		for i := range denDst {
			denDst[i] = denSrc[i] + dDen
		}
		denSeg := denDst[nz0:nz1]
		signSeg := dSign[nz0:nz1]
		phiSeg := e.phiFlip[int(colOff)+nz0 : int(colOff)+nz1]
		for i := range denSeg {
			denSeg[i] += 2.0 * fcbSignNew * signSeg[i] * phiSeg[i]
		}
	} else {
		copy(denDst, denSrc)
		var g1 float32
		var dDen float32
		g1 = 1.0
		for pos := fcbPosNew; pos < int32(fcbSubfrlen); pos += lag {
			colOff := celpPhiColOffset(pos)
			for i := 0; i < int(fcbNPulses); i++ {
				g2 := g1
				pulsePos := sc.fcbStates[ri][fcbStateIdx].pulsePositions[i]
				pulseSgn := sc.fcbStates[ri][fcbStateIdx].pulseSigns[i]
				for posq := pulsePos; posq < int32(fcbSubfrlen); posq += lag {
					dDen += g2 * e.phiFlip[int(colOff+posq)] * pulseSgn
					g2 *= pitchSharp
				}
			}
			g1 *= pitchSharp
		}
		dDen *= 2.0 * fcbSignNew
		g1 = 1.0
		for pos1 := fcbPosNew; pos1 < int32(fcbSubfrlen); pos1 += lag {
			colOff := celpPhiColOffset(pos1)
			g2 := g1
			for pos2 := fcbPosNew; pos2 < int32(fcbSubfrlen); pos2 += lag {
				dDen += g2 * e.phiFlip[int(colOff+pos2)]
				g2 *= pitchSharp
			}
			g1 *= pitchSharp
		}
		for i := range denDst {
			denDst[i] += dDen
		}
		var ddDenBuf [smplMaxSfLen]float32
		ddDen := ddDenBuf[:]
		g1 = 1.0
		for pos := fcbPosNew; pos < int32(fcbSubfrlen); pos += lag {
			nz0, nz1 := celpNonZeroRange(pos, percRespLen, fcbSubfrlen)
			colOff := celpPhiColOffset(pos)
			g2 := g1
			for k := int32(0); k < int32(fcbSubfrlen); k += lag {
				startI := int32(nz0) - k
				if startI < 0 {
					startI = 0
				}
				endI := int32(fcbSubfrlen) - k
				if int32(nz1)-k < endI {
					endI = int32(nz1) - k
				}
				for i := startI; i < endI; i++ {
					ddDen[i] += g2 * e.phiFlip[int(colOff+i+k)]
				}
				g2 *= pitchSharp
			}
			g1 *= pitchSharp
		}
		for i := range denDst {
			denDst[i] += 2.0 * fcbSignNew * dSign[i] * ddDen[i]
		}
	}

	if fcbNPulses > 0 {
		copy(dst.pulsePositions[:fcbNPulses], src.pulsePositions[:fcbNPulses])
		copy(dst.pulseSigns[:fcbNPulses], src.pulseSigns[:fcbNPulses])
	}
	dst.pulsePositions[fcbNPulses] = fcbPosNew
	dst.pulseSigns[fcbNPulses] = fcbSignNew

	newNPulses := fcbNPulses + 1
	q := sc.q[:fcbSubfrlen]
	celpQ(numDst, denDst, fcbSubfrlen, q)
	sortIx := sc.sortIx[:]
	celpGetMaxiK(q, sortIx, fcbSubfrlen, numsurv)
	for i := 0; i < numsurv; i++ {
		pos := int(sortIx[i])
		sgntr := fcbSgntrBase + e.sgntrs[pos]
		if sc.isUnique(sgntr) {
			sc.fcbCandidates[sc.fcbCandidatesSize] = fcb{wnrg: q[pos], nPulses: newNPulses, posNew: int32(pos), signNew: dSign[pos], sgntr: sgntr, fcbStateIdx: idx}
			sc.fcbCandidatesSize++
			sc.uniqueSgntr[sc.uniqueSgntrSize] = sgntr
			sc.uniqueSgntrSize++
		}
	}
}

func TestCelpAddPulseBitExact(t *testing.T) {
	e := NewCelpEncoder(false, 32, 80, 4)
	for i := range e.phiFlip {
		e.phiFlip[i] = float32(math.Sin(float64(i)*0.13)) * 0.01
	}
	cases := []struct {
		pitchSharp float32
		lag        int32
	}{
		{0, 0},
		{0.9881, 40},
		{0.9881, 60},
	}
	for _, tc := range cases {
		for _, pos := range []int32{0, 31, 79} {
			for _, np := range []int32{0, 3} {
				for _, sign := range []float32{1, -1} {
					scRef := newFcbSearchScratch()
					src := &scRef.fcbStates[scRef.readIdx][0]
					for i := 0; i < e.fcbSubfrlen; i++ {
						src.num[i] = float32(math.Sin(float64(i*3)+float64(pos))) * 0.1
						src.den[i] = float32(i%11+1)*0.05 + 0.01
						src.pulsePositions[i] = int32((i*7 + int(pos)) % e.fcbSubfrlen)
						src.pulseSigns[i] = float32(1 - 2*(i%2))
					}
					scRef.fcbs[0] = fcb{
						wnrg:        0.3,
						nPulses:     np,
						posNew:      pos,
						signNew:     sign,
						fcbStateIdx: 0,
						sgntr:       12345,
					}
					scRef.fcbsSize = 1
					dAbs := make([]float32, e.fcbSubfrlen)
					dSign := make([]float32, e.fcbSubfrlen)
					for i := 0; i < e.fcbSubfrlen; i++ {
						dAbs[i] = float32(math.Abs(math.Sin(float64(i*5+7)))) * 2
						dSign[i] = float32(1 - 2*((i+int(pos))%2))
					}
					scNew := scRef
					const numsurv = 4
					celpAddPulseReference(e, &scRef, 0, dAbs, dSign, numsurv, 0, tc.lag, tc.pitchSharp)
					e.addPulse(&scNew, 0, dAbs, dSign, numsurv, 0, tc.lag, tc.pitchSharp)

					if scNew.fcbCandidatesSize != scRef.fcbCandidatesSize ||
						scNew.uniqueSgntrSize != scRef.uniqueSgntrSize {
						t.Fatalf("sharp=%v lag=%d pos=%d np=%d sign=%v: sizes %d/%d want %d/%d",
							tc.pitchSharp, tc.lag, pos, np, sign,
							scNew.fcbCandidatesSize, scNew.uniqueSgntrSize,
							scRef.fcbCandidatesSize, scRef.uniqueSgntrSize)
					}
					for i := 0; i < scRef.fcbCandidatesSize; i++ {
						if scNew.fcbCandidates[i] != scRef.fcbCandidates[i] {
							t.Fatalf("sharp=%v lag=%d pos=%d np=%d sign=%v candidate %d: got %+v want %+v",
								tc.pitchSharp, tc.lag, pos, np, sign, i,
								scNew.fcbCandidates[i], scRef.fcbCandidates[i])
						}
					}
					for i := 0; i < scRef.uniqueSgntrSize; i++ {
						if scNew.uniqueSgntr[i] != scRef.uniqueSgntr[i] {
							t.Fatalf("sharp=%v lag=%d pos=%d np=%d sign=%v sgntr %d: got %d want %d",
								tc.pitchSharp, tc.lag, pos, np, sign, i,
								scNew.uniqueSgntr[i], scRef.uniqueSgntr[i])
						}
					}
					wi := scRef.writeIdx
					dstNew := &scNew.fcbStates[wi][0]
					dstRef := &scRef.fcbStates[wi][0]
					for i := 0; i < e.fcbSubfrlen; i++ {
						if math.Float32bits(scNew.q[i]) != math.Float32bits(scRef.q[i]) ||
							math.Float32bits(dstNew.num[i]) != math.Float32bits(dstRef.num[i]) ||
							math.Float32bits(dstNew.den[i]) != math.Float32bits(dstRef.den[i]) {
							t.Fatalf("sharp=%v lag=%d pos=%d np=%d sign=%v idx=%d: q/num/den mismatch",
								tc.pitchSharp, tc.lag, pos, np, sign, i)
						}
					}
					for i := 0; i < numsurv; i++ {
						if scNew.sortIx[i] != scRef.sortIx[i] {
							t.Fatalf("sharp=%v lag=%d pos=%d np=%d sign=%v sortIx %d: got %d want %d",
								tc.pitchSharp, tc.lag, pos, np, sign, i,
								scNew.sortIx[i], scRef.sortIx[i])
						}
					}
					for p := int32(0); p <= np; p++ {
						if dstNew.pulsePositions[p] != dstRef.pulsePositions[p] ||
							math.Float32bits(dstNew.pulseSigns[p]) != math.Float32bits(dstRef.pulseSigns[p]) {
							t.Fatalf("sharp=%v lag=%d pos=%d np=%d sign=%v pulse %d mismatch",
								tc.pitchSharp, tc.lag, pos, np, sign, p)
						}
					}
				}
			}
		}
	}
}

func celpFiltMaReference(x []float32, xBase, n int, coef []float32, coefLen int, y []float32) {
	var i int
	if coef[0] == 1.0 {
		for k := 0; k < n; k++ {
			y[k] = x[xBase+k] + coef[1]*x[xBase+k-1]
		}
		i = 2
	} else {
		for k := 0; k < n; k++ {
			y[k] = coef[0] * x[xBase+k]
		}
		i = 1
	}
	for i < coefLen {
		for k := 0; k < n; k++ {
			y[k] += coef[i] * x[xBase+k-i]
		}
		i++
	}
}

func TestCelpFiltMa(t *testing.T) {
	x := make([]float32, 256)
	for i := range x {
		x[i] = float32((i*7)%19-9) * 0.07
	}
	const xBase = 40
	for _, coefLen := range []int{2, 3, 8, 32} {
		for _, first := range []float32{1.0, 0.75} {
			coef := make([]float32, coefLen)
			for i := range coef {
				coef[i] = float32((i*5)%11-5) * 0.03
			}
			coef[0] = first
			for _, n := range []int{1, 7, 8, 9, 17, 32} {
				got := make([]float32, n)
				want := make([]float32, n)
				celpFiltMa(x, xBase, n, coef, coefLen, got)
				celpFiltMaReference(x, xBase, n, coef, coefLen, want)
				for i := range want {
					if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
						t.Fatalf("coefLen=%d first=%v n=%d idx=%d: %v != %v",
							coefLen, first, n, i, got[i], want[i])
					}
				}
			}
		}
	}
}

// TestCelpEncodeUnvoicedRuns: unvoiced subframe (lags[1]<=0) → acb_idx[MAIN]==-1,
// exc_lpc length == fcb_subfrlen, n_pulses>=0. Mirrors encode_unvoiced_runs.
func TestCelpEncodeUnvoicedRuns(t *testing.T) {
	// Source of truth: https://github.com/oxidezap/whatsapp-rust/blob/ed12f359a086b28e807ba236f0977af1000859fe/wacore/src/voip/mlow/smpl_celp.rs#L2210-L2239
	percRespLen, fcbSubfrlen := 32, 80
	enc := NewCelpEncoder(false, percRespLen, fcbSubfrlen, 4)
	resLpc := celpSineVec(fcbSubfrlen, 0.3, 0.1)
	var predcoef [17]float32
	predcoef[0] = 1.0
	predcoef[1] = -0.5
	percWghtResp := make([]float32, percRespLen)
	percWghtResp[0] = 1.0
	lags := []float32{0, 0, 0}
	surv := make([]int16, smplMaxPulsesPerSf)
	for i := range surv {
		surv[i] = 1
	}
	out := enc.EncodeSubframe(resLpc, &predcoef, percWghtResp, lags, [2]float32{1.0, 1.0}, [2]int16{8, 8}, surv)
	if out.AcbIdx[smplCelpIdxMain] != -1 {
		t.Errorf("unvoiced acb_idx[MAIN]=%d want -1", out.AcbIdx[smplCelpIdxMain])
	}
	if len(out.ExcLpc) != fcbSubfrlen {
		t.Errorf("exc_lpc len %d want %d", len(out.ExcLpc), fcbSubfrlen)
	}
	if out.NPulses[smplCelpIdxMain] < 0 {
		t.Errorf("n_pulses[MAIN]=%d", out.NPulses[smplCelpIdxMain])
	}
}

// TestCelpEncodeVoicedRuns: voiced (integer lag 60) → acb_idx[MAIN]>=0. Mirrors encode_voiced_runs.
func TestCelpEncodeVoicedRuns(t *testing.T) {
	// Source of truth: https://github.com/oxidezap/whatsapp-rust/blob/ed12f359a086b28e807ba236f0977af1000859fe/wacore/src/voip/mlow/smpl_celp.rs#L2241-L2274
	percRespLen, fcbSubfrlen := 32, 80
	enc := NewCelpEncoder(false, percRespLen, fcbSubfrlen, 4)
	for i := range enc.acbState {
		enc.acbState[i] = float32(math.Sin(float64(float32(i) * 0.2)))
	}
	resLpc := celpSineVec(fcbSubfrlen, 0.25, 0.2)
	var predcoef [17]float32
	predcoef[0] = 1.0
	predcoef[1] = -0.4
	percWghtResp := make([]float32, percRespLen)
	percWghtResp[0] = 1.0
	lags := []float32{60, 60, 60}
	surv := make([]int16, smplMaxPulsesPerSf)
	for i := range surv {
		surv[i] = 2
	}
	out := enc.EncodeSubframe(resLpc, &predcoef, percWghtResp, lags, [2]float32{1.0, 1.0}, [2]int16{6, 6}, surv)
	if out.AcbIdx[smplCelpIdxMain] < 0 {
		t.Errorf("voiced acb_idx[MAIN]=%d want >=0", out.AcbIdx[smplCelpIdxMain])
	}
	if len(out.ExcLpc) != fcbSubfrlen {
		t.Errorf("exc_lpc len %d want %d", len(out.ExcLpc), fcbSubfrlen)
	}
}

// TestCelpEncodeVoicedFractionalGreedy: high-rate + surv[max-2]==1 → greedy path;
// fractional lag exercises the interpolation branch. Mirrors encode_voiced_fractional_lag_greedy_runs.
func TestCelpEncodeVoicedFractionalGreedy(t *testing.T) {
	// Source of truth: https://github.com/oxidezap/whatsapp-rust/blob/ed12f359a086b28e807ba236f0977af1000859fe/wacore/src/voip/mlow/smpl_celp.rs#L2276-L2308
	percRespLen, fcbSubfrlen := 32, 80
	enc := NewCelpEncoder(false, percRespLen, fcbSubfrlen, 4)
	for i := range enc.acbState {
		enc.acbState[i] = float32(math.Sin(float64(float32(i) * 0.17)))
	}
	resLpc := celpSineVec(fcbSubfrlen, 0.25, 0.2)
	var predcoef [17]float32
	predcoef[0] = 1.0
	predcoef[1] = -0.4
	percWghtResp := make([]float32, percRespLen)
	percWghtResp[0] = 1.0
	lags := []float32{55.5, 55.5, 55.5}
	surv := make([]int16, smplMaxPulsesPerSf)
	for i := range surv {
		surv[i] = 1
	}
	out := enc.EncodeSubframe(resLpc, &predcoef, percWghtResp, lags, [2]float32{1.0, 1.0}, [2]int16{4, 4}, surv)
	if out.AcbIdx[smplCelpIdxMain] < 0 {
		t.Errorf("voiced-frac acb_idx[MAIN]=%d want >=0", out.AcbIdx[smplCelpIdxMain])
	}
	if len(out.ExcLpc) != fcbSubfrlen {
		t.Errorf("exc_lpc len %d want %d", len(out.ExcLpc), fcbSubfrlen)
	}
}
