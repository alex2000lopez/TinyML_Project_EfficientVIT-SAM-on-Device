package com.tinyml.samlive

import kotlin.math.sqrt

/**
 * Object memory (proposal 3.6, offline port in scripts/leak_eval.py):
 *  - fingerprint of an object = mean of the frame-centred image embedding (256 x 64 x 64, minus the frame's mean feature over the valid
 *    cells) inside its mask, L2-normalised; a small bank of recent fingerprints is kept per object, refreshed while it is tracked;
 *  - search = cosine similarity of every valid embedding cell (centred) with the bank (max over the bank), prompt clicks at the top
 *    peaks inside the high-similarity region around the best cell;
 *  - verification = fingerprint of the mask SAM returns for that prompt against the bank (mask-level score, AUC 0.87-0.89 offline).
 * All functions work on the decoder thread's arrays; the 64-grid cell (i, j) covers the 256-grid cells 4i..4i+3 x 4j..4j+3 and the
 * 512-frame pixels 8i..8i+7 x 8j..8j+7.
 */
object ObjectMemory {
    private const val HW = 64 * 64

    fun cells(w: Int, h: Int) = intArrayOf((w + 7) / 8, (h + 7) / 8)   // valid cells (wc, hc) of a w x h frame (512 frame)

    /** frame mean feature over the valid cells */
    fun frameMean(emb: FloatArray, wc: Int, hc: Int, out: FloatArray) {
        val n = (wc * hc).toFloat()
        for (c in 0 until 256) {
            val o = c * HW; var s = 0f
            for (i in 0 until hc) { val r = o + i * 64; for (j in 0 until wc) s += emb[r + j] }
            out[c] = s / n
        }
    }

    /** fraction of each 64-grid cell covered by the mask (256-grid logits > 0, inside mw x mh); returns the total weight */
    fun cellWeights(mask: FloatArray, mw: Int, mh: Int, out: FloatArray): Float {
        java.util.Arrays.fill(out, 0f); var tot = 0f
        for (y in 0 until mh) { val i = y shr 2; for (x in 0 until mw) if (mask[y * 256 + x] > 0f) out[i * 64 + (x shr 2)] += 1f / 16f }
        for (v in out) tot += v
        return tot
    }

    /** centred, L2-normalised fingerprint from cell weights, or null if the mask covers less than half a cell */
    fun fingerprint(emb: FloatArray, mean: FloatArray, wts: FloatArray, tot: Float): FloatArray? {
        if (tot < 0.5f) return null
        var nz = 0; for (v in wts) if (v > 0f) nz++
        val idx = IntArray(nz); val wv = FloatArray(nz); var k = 0
        for (p in 0 until HW) if (wts[p] > 0f) { idx[k] = p; wv[k] = wts[p]; k++ }
        val f = FloatArray(256); var nrm = 0f
        for (c in 0 until 256) {
            val o = c * HW; var s = 0f
            for (q in 0 until nz) s += wv[q] * emb[o + idx[q]]
            val v = s / tot - mean[c]; f[c] = v; nrm += v * v
        }
        nrm = sqrt(nrm); if (nrm < 1e-8f) return null
        for (c in 0 until 256) f[c] /= nrm
        return f
    }

    fun bestCos(fp: FloatArray, bank: List<FloatArray>): Float {
        var best = -1f
        for (b in bank) { var d = 0f; for (c in 0 until 256) d += b[c] * fp[c]; if (d > best) best = d }
        return best
    }

    /** similarity map (64 x 64, -1 outside the valid cells): max over the bank of cos(fingerprint, centred cell feature) */
    fun simMap(emb: FloatArray, mean: FloatArray, bank: List<FloatArray>, wc: Int, hc: Int, out: FloatArray, nrm: FloatArray, dots: Array<FloatArray>) {
        val nb = minOf(bank.size, dots.size)
        java.util.Arrays.fill(nrm, 0f); for (b in 0 until nb) java.util.Arrays.fill(dots[b], 0f)
        for (c in 0 until 256) {
            val o = c * HW; val m = mean[c]
            for (i in 0 until hc) {
                val r = i * 64
                for (j in 0 until wc) { val p = r + j; val d = emb[o + p] - m; nrm[p] += d * d }
            }
            for (b in 0 until nb) {
                val bc = bank[b][c]; val dt = dots[b]
                for (i in 0 until hc) { val r = i * 64; for (j in 0 until wc) { val p = r + j; dt[p] += bc * (emb[o + p] - m) } }
            }
        }
        java.util.Arrays.fill(out, -1f)
        for (i in 0 until hc) for (j in 0 until wc) {
            val p = i * 64 + j; val inv = 1f / (sqrt(nrm[p]) + 1e-6f); var best = -1f
            for (b in 0 until nb) { val v = dots[b][p] * inv; if (v > best) best = v }
            out[p] = best
        }
    }

    /** up to [k] prompt cells: 3x3 local maxima inside the 8-connected region of cells >= median + 0.6 (max - median) that contains the
     *  best cell, highest first. Returns (i, j) pairs flattened, and the peak value in [peak]. */
    fun peaks(sm: FloatArray, wc: Int, hc: Int, k: Int, peak: FloatArray): IntArray {
        val vals = FloatArray(wc * hc); var n = 0; var best = 0; var bv = -2f
        for (i in 0 until hc) for (j in 0 until wc) { val v = sm[i * 64 + j]; vals[n++] = v; if (v > bv) { bv = v; best = i * 64 + j } }
        vals.sort(); val med = vals[n / 2]; val thr = med + 0.6f * (bv - med); peak[0] = bv
        val reg = BooleanArray(HW); val stack = IntArray(HW); var sp = 0; stack[sp++] = best; reg[best] = true
        while (sp > 0) {
            val p = stack[--sp]; val pi = p / 64; val pj = p % 64
            for (di in -1..1) for (dj in -1..1) { val qi = pi + di; val qj = pj + dj
                if (qi < 0 || qj < 0 || qi >= hc || qj >= wc) continue
                val q = qi * 64 + qj; if (!reg[q] && sm[q] >= thr) { reg[q] = true; stack[sp++] = q } }
        }
        val cand = ArrayList<Int>()
        for (i in 0 until hc) for (j in 0 until wc) {
            val p = i * 64 + j; if (!reg[p]) continue; val v = sm[p]; var isMax = true
            for (di in -1..1) for (dj in -1..1) { val qi = i + di; val qj = j + dj
                if (qi < 0 || qj < 0 || qi >= 64 || qj >= 64) continue
                if (sm[qi * 64 + qj] > v) isMax = false }
            if (isMax) cand.add(p)
        }
        cand.sortByDescending { sm[it] }
        val out = IntArray(2 * minOf(k, cand.size))
        for (q in 0 until out.size / 2) { out[2 * q] = cand[q] / 64; out[2 * q + 1] = cand[q] % 64 }
        return out
    }

    /** does the mask (256-grid logits > 0, inside mw x mh) reach the outer [b] cells of the frame, i.e. is the object partly out of view */
    fun touchesBorder(m: FloatArray, mw: Int, mh: Int, b: Int = 2): Boolean {
        for (y in 0 until mh) {
            val edgeRow = y < b || y >= mh - b
            for (x in 0 until mw) if ((edgeRow || x < b || x >= mw - b) && m[y * 256 + x] > 0f) return true
        }
        return false
    }

    /** grow a 256-grid logit mask by one cell (3x3 max) inside mw x mh: the held region gets wider while the object is not seen */
    fun dilate(m: FloatArray, mw: Int, mh: Int) {
        val src = m.copyOf()
        for (y in 0 until mh) for (x in 0 until mw) {
            var v = src[y * 256 + x]
            for (dy in -1..1) { val yy = y + dy; if (yy < 0 || yy >= mh) continue
                for (dx in -1..1) { val xx = x + dx; if (xx < 0 || xx >= mw) continue; val s = src[yy * 256 + xx]; if (s > v) v = s } }
            m[y * 256 + x] = v
        }
    }
}
