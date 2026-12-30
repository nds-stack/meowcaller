package mlow

import (
	"math"
	"testing"
)

// TestPitchEstimatorGroundTruth feeds the C encoder's exact per-frame ltp_buf + F2
// into the ported estimator (threading the cross-frame predictor, seeding
// prev_lagblk/prev_lagidx per frame from the dump) and requires convergence to the
// C smpl_pitch: exact laginds + blockseg_idx, pitchcorr/avg_lag within 1e-3, harm
// within the cache-aliasing tol. Mirrors pitch_estimator_matches_c_ground_truth.
func TestPitchEstimatorGroundTruth(t *testing.T) {
	// Source of truth: https://github.com/oxidezap/whatsapp-rust/blob/ed12f359a086b28e807ba236f0977af1000859fe/wacore/src/voip/mlow/smpl_pitch_enc.rs#L1246-L1326
	var recs []struct {
		Frame       int       `json:"frame"`
		Cav         int       `json:"cav"`
		PrevLagblk  int32     `json:"prev_lagblk"`
		PrevLagidx  int32     `json:"prev_lagidx"`
		LtpBuf      []float32 `json:"ltp_buf"`
		F2          []float32 `json:"F2"`
		Pitchcorr   float32   `json:"pitchcorr"`
		AvgLag      float32   `json:"avg_lag"`
		Harm        float32   `json:"harm"`
		BlocksegIdx int       `json:"blockseg_idx"`
		Laginds     []int32   `json:"laginds"`
	}
	loadJSON(t, "pitchio_ground_truth.json", &recs)
	if len(recs) < 30 {
		t.Fatalf("expected >=30 records, got %d", len(recs))
	}

	var st PitchEstState
	var maxPcErr, maxAvgErr, maxHarmErr float32
	lagMism, bsxMism, checked := 0, 0, 0
	for _, rec := range recs {
		cav := rec.Cav != 0
		st.PrevLagblk = rec.PrevLagblk
		st.PrevLagidx = rec.PrevLagidx
		if len(rec.LtpBuf) != MaxLTPBufLen {
			t.Fatalf("frame %d: ltp_buf len %d != %d", rec.Frame, len(rec.LtpBuf), MaxLTPBufLen)
		}
		var f2 [SmplFLen]float32
		copy(f2[:], rec.F2)

		res := SmplPitch(&st, rec.LtpBuf, &f2, cav)

		if cav {
			if d := absf32(res.Pitchcorr - rec.Pitchcorr); d > maxPcErr {
				maxPcErr = d
			}
			if d := absf32(res.AvgLag - rec.AvgLag); d > maxAvgErr {
				maxAvgErr = d
			}
			if d := absf32(res.HarmStrength - rec.Harm); d > maxHarmErr {
				maxHarmErr = d
			}
			for sf := 0; sf < NumSubframes; sf++ {
				if res.Laginds[sf] != rec.Laginds[sf] {
					lagMism++
					break
				}
			}
			if res.BlocksegIdx != rec.BlocksegIdx {
				bsxMism++
			}
			checked++
		}
	}
	t.Logf("checked=%d maxPcErr=%g maxAvgErr=%g maxHarmErr=%g lagMism=%d bsxMism=%d",
		checked, maxPcErr, maxAvgErr, maxHarmErr, lagMism, bsxMism)
	if checked < 20 {
		t.Fatalf("too few active frames checked: %d", checked)
	}
	if maxPcErr >= 1e-3 {
		t.Errorf("pitchcorr diverges: max_err=%g", maxPcErr)
	}
	if maxAvgErr >= 1e-3 {
		t.Errorf("avg_lag diverges: max_err=%g", maxAvgErr)
	}
	if lagMism != 0 {
		t.Errorf("per-subframe laginds diverge on %d frames", lagMism)
	}
	if bsxMism != 0 {
		t.Errorf("blockseg_idx diverges on %d frames", bsxMism)
	}
	if maxHarmErr >= 0.05 {
		t.Errorf("harm_strength diverges beyond cache-aliasing tol: %g", maxHarmErr)
	}
}

func absf32(x float32) float32 { return float32(math.Abs(float64(x))) }

func peCalcCE2Reference(c, e2, ltpbuf []float32, ltpbufLen, numsubfrs int) {
	t := ltpbufLen - peLagSubfrlenStage1*numsubfrs
	for sf := 0; sf < numsubfrs; sf++ {
		tgt := ltpbuf[t : t+20]
		reg0 := t - peMinpitchStage1
		for i := 0; i < peNumLagsStage1; i++ {
			var r float32
			for j := 0; j < 20; j++ {
				r += tgt[j] * ltpbuf[reg0-i+j]
			}
			c[sf*peNumLagsStage1+i] = r
		}
		var nrg float32
		for j := 0; j < 20; j++ {
			nrg += tgt[j] * tgt[j]
		}
		e2[sf] = maxF32(nrg, 1e-9)
		t += peLagSubfrlenStage1
	}
}

func TestPeCalcCE2(t *testing.T) {
	buf := make([]float32, 400)
	for i := range buf {
		buf[i] = float32(math.Sin(float64(i)*0.31)+math.Cos(float64(i)*0.07)) * 0.25
	}
	cGot := make([]float32, 8*peNumLagsStage1)
	eGot := make([]float32, 8)
	peCalcCE2(cGot, eGot, buf, 326, 8)
	cWant := make([]float32, len(cGot))
	eWant := make([]float32, len(eGot))
	peCalcCE2Reference(cWant, eWant, buf, 326, 8)
	for i := range cWant {
		if math.Float32bits(cGot[i]) != math.Float32bits(cWant[i]) {
			t.Fatalf("c[%d]: got %v want %v", i, cGot[i], cWant[i])
		}
	}
	for i := range eWant {
		if math.Float32bits(eGot[i]) != math.Float32bits(eWant[i]) {
			t.Fatalf("e[%d]: got %v want %v", i, eGot[i], eWant[i])
		}
	}
}

func peUpsampCReference(buf []float32, xEnd, yEnd, length int) {
	f0 := peInterpolFiltC[0]
	f1 := peInterpolFiltC[1]
	f2 := peInterpolFiltC[2]
	f3 := peInterpolFiltC[3]
	xi := xEnd
	yi := yEnd
	for k := 0; k < length; k++ {
		var tmp float32
		tmp += (buf[xi-3] + buf[xi+4]) * f0
		tmp += (buf[xi-2] + buf[xi+3]) * f1
		tmp += (buf[xi-1] + buf[xi+2]) * f2
		tmp += (buf[xi] + buf[xi+1]) * f3
		buf[yi] = tmp
		buf[yi-1] = buf[xi]
		yi -= 2
		xi--
	}
}

func peUpsampEReference(buf []float32, xEnd, yEnd, length int) {
	xi := xEnd
	yi := yEnd
	for k := 0; k < length; k++ {
		v := (buf[xi] + buf[xi+1]) * 0.5
		buf[yi] = v
		yi--
		buf[yi] = buf[xi]
		yi--
		xi--
	}
}

func TestPeDotProd40Quad(t *testing.T) {
	a := make([]float32, 80)
	b := make([]float32, 400)
	for i := range a {
		a[i] = float32(math.Sin(float64(i)*0.11)) * 0.7
	}
	for i := range b {
		b[i] = float32(math.Cos(float64(i)*0.13)) * 0.5
	}
	got := peDotProd40Quad(a, b[1:], b[11:], b[50:], b[200:])
	want := [4]float32{
		peDotProd40(a, b[1:]), peDotProd40(a, b[11:]),
		peDotProd40(a, b[50:]), peDotProd40(a, b[200:]),
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("idx %d: got %v want %v", i, got[i], want[i])
		}
	}
}

func TestPeUpsampCores(t *testing.T) {
	cases := []struct{ n, xEnd, yEnd, length int }{
		{600, 200, 550, 32},
		{600, 150, 500, 29},
		{200, 50, 150, 1},
		{400, 80, 350, 4},
		{2500, 43, 75, 32},
		{2500, 433, 651, 32},
	}
	for _, tc := range cases {
		base := make([]float32, tc.n)
		for i := range base {
			base[i] = float32(math.Sin(float64(i)*0.17)+math.Cos(float64(i)*0.05)) * 0.4
		}
		want := append([]float32(nil), base...)
		got := append([]float32(nil), base...)
		peUpsampCReference(want, tc.xEnd, tc.yEnd, tc.length)
		peUpsampCCore(got, tc.xEnd, tc.yEnd, tc.length)
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("C %+v idx=%d: got %v want %v", tc, i, got[i], want[i])
			}
		}
		want = append([]float32(nil), base...)
		got = append([]float32(nil), base...)
		peUpsampEReference(want, tc.xEnd, tc.yEnd, tc.length)
		peUpsampECore(got, tc.xEnd, tc.yEnd, tc.length)
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("E %+v idx=%d: got %v want %v", tc, i, got[i], want[i])
			}
		}
	}
}

func TestPeGetMaxiK(t *testing.T) {
	x := []float32{1, 3, 2, 3, 1}
	var taken [8]bool
	out := make([]int, 6)
	n := peGetMaxiK(x, 5, taken[:], out)
	want := []int{1, 3, 2, 0, 4}
	if n != len(want) {
		t.Fatalf("count=%d want %d", n, len(want))
	}
	for i := range want {
		if out[i] != want[i] {
			t.Fatalf("out=%v want %v", out[:n], want)
		}
	}
	if got := peGetMaxiK(x, 0, taken[:], out); got != 0 {
		t.Fatalf("k=0 count=%d want 0", got)
	}
	y := []float32{1, float32(math.NaN()), 2}
	n = peGetMaxiK(y, 3, taken[:], out)
	wantNaN := []int{2, 0, 1}
	if n != len(wantNaN) {
		t.Fatalf("nan count=%d want %d", n, len(wantNaN))
	}
	for i := range wantNaN {
		if out[i] != wantNaN[i] {
			t.Fatalf("nan out=%v want %v", out[:n], wantNaN)
		}
	}
}
