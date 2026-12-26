use ndarray::{Array2, Zip};

use super::Adam;

impl Adam {
    pub fn new(shape: (usize, usize)) -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            timestep: 0,
            m: Array2::zeros(shape),
            v: Array2::zeros(shape),
        }
    }

    pub fn step(&mut self, params: &mut Array2<f32>, grads: &Array2<f32>, lr: f32) {
        // Advance timestep and precompute scalar bias-correction factors.
        self.timestep += 1;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let one_minus_b1 = 1.0 - b1;
        let one_minus_b2 = 1.0 - b2;
        let inv_bias1 = 1.0 / (1.0 - b1.powi(self.timestep as i32));
        let inv_bias2 = 1.0 / (1.0 - b2.powi(self.timestep as i32));
        let eps = self.epsilon;

        // Update moments and parameters in place: zero temporary weight matrices.
        Zip::from(params)
            .and(&mut self.m)
            .and(&mut self.v)
            .and(grads)
            .for_each(|p, m, v, &g| {
                *m = *m * b1 + g * one_minus_b1;
                *v = *v * b2 + (g * g) * one_minus_b2;
                let m_hat = *m * inv_bias1;
                let v_hat = *v * inv_bias2;
                *p -= (m_hat / (v_hat.sqrt() + eps)) * lr;
            });
    }
}
