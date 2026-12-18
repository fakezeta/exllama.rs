//! Staged scalar Qwen4 gated-residual reference (not connected to dispatch).
//! Adapted from MIT-licensed ExLlamaV3 `modules/hyperconnections.py`, revision
//! 01194eba7a506a160ec9e05c8e172f2361a0b519, `GatedResidual._mix_ref`.

pub(crate) struct GatedResidual<'a> {
    pub heads: usize,
    pub dim: usize,
    pub rank: usize,
    pub eps: f32,
    /// Per-stream norm weights, already including the upstream +1 offset.
    pub norm: &'a [f32],
    /// Row-major (rank, heads * dim).
    pub down: &'a [f32],
    /// Row-major (heads * dim, rank).
    pub up: &'a [f32],
    /// Optional row-major (heads, heads * dim), absent for the final mixer.
    pub inject: Option<&'a [f32]>,
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

impl GatedResidual<'_> {
    pub(crate) fn mix(
        &self,
        streams: &[f32],
    ) -> Result<(Option<Vec<f32>>, Vec<f32>), &'static str> {
        let width = self
            .heads
            .checked_mul(self.dim)
            .ok_or("hyperconnection shape overflow")?;
        let project = width
            .checked_mul(self.rank)
            .ok_or("hyperconnection shape overflow")?;
        let inject_width = width
            .checked_mul(self.heads)
            .ok_or("hyperconnection shape overflow")?;
        if self.heads == 0
            || self.dim == 0
            || self.rank == 0
            || !self.eps.is_finite()
            || self.eps <= 0.0
            || streams.len() != width
            || self.norm.len() != width
            || self.down.len() != project
            || self.up.len() != project
            || self.inject.is_some_and(|x| x.len() != inject_width)
        {
            return Err("invalid hyperconnection geometry");
        }
        let mut normed = vec![0.0; width];
        for (h, stream) in streams.chunks_exact(self.dim).enumerate() {
            let rms = (stream.iter().map(|x| x * x).sum::<f32>() / self.dim as f32 + self.eps)
                .sqrt()
                .recip();
            for i in 0..self.dim {
                normed[h * self.dim + i] = stream[i] * rms * self.norm[h * self.dim + i];
            }
        }
        let low: Vec<f32> = self
            .down
            .chunks_exact(width)
            .map(|w| {
                let x = crate::tensor::dot(w, &normed) / self.heads as f32;
                x * sigmoid(x)
            })
            .collect();
        let mut mixed = vec![0.0; self.dim];
        for (i, w) in self.up.chunks_exact(self.rank).enumerate() {
            mixed[i % self.dim] +=
                sigmoid(crate::tensor::dot(w, &low)) * normed[i] / self.heads as f32;
        }
        let post = self.inject.map(|w| {
            w.chunks_exact(width)
                .map(|row| 2.0 * sigmoid(crate::tensor::dot(row, &normed) / self.heads as f32))
                .collect()
        });
        Ok((post, mixed))
    }
}

pub(crate) fn apply(
    streams: &mut [f32],
    dim: usize,
    post: &[f32],
    output: &[f32],
) -> Result<(), &'static str> {
    if dim == 0 || output.len() != dim || post.len().checked_mul(dim) != Some(streams.len()) {
        return Err("invalid hyperconnection apply geometry");
    }
    for (stream, &scale) in streams.chunks_exact_mut(dim).zip(post) {
        for (x, &y) in stream.iter_mut().zip(output) {
            *x += scale * y;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_pinned_upstream_reference() {
        let v: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/golden/qwen4_gated_residual.json"))
                .unwrap();
        let array = |name: &str| -> Vec<f32> {
            v[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        let (streams, norm, down, up, inject) = (
            array("streams"),
            array("norm"),
            array("down"),
            array("up"),
            array("inject"),
        );
        let op = GatedResidual {
            heads: 4,
            dim: 8,
            rank: 3,
            eps: 1e-5,
            norm: &norm,
            down: &down,
            up: &up,
            inject: Some(&inject),
        };
        let (post, mixed) = op.mix(&streams).unwrap();
        for (actual, expected) in [(post.unwrap(), array("post")), (mixed, array("mixed"))] {
            assert_eq!(actual.len(), expected.len());
            assert!(actual
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-6));
        }
        assert!(op.mix(&streams[..31]).is_err());
        let mut updated = streams.clone();
        assert!(apply(&mut updated, 8, &[1.0; 4], &[0.5; 8]).is_ok());
        assert!(updated
            .iter()
            .zip(streams)
            .all(|(a, b)| (*a - b - 0.5).abs() < 1e-6));
        assert!(apply(&mut updated, 8, &[1.0; 3], &[0.5; 8]).is_err());
    }
}
