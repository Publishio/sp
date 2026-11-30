use std::collections::HashMap;

use burn::tensor::{Bool, Distribution, Tensor, TensorData, activation, backend::Backend};

#[derive(Clone)]
pub struct LayerNorm<B: Backend> {
    weight: Tensor<B, 1>,
    bias: Tensor<B, 1>,
    eps: f32,
    rms: bool,
}

impl<B: Backend> LayerNorm<B> {
    pub fn new(device: &B::Device, dim: usize) -> Self {
        Self {
            weight: Tensor::<B, 1>::ones([dim], device),
            bias: Tensor::<B, 1>::zeros([dim], device),
            eps: 1e-6,
            rms: false,
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let batch = x.shape().dims[0];
        let tokens = x.shape().dims[1];
        let dim = x.shape().dims[2];

        let normalized = if self.rms {
            let variance = x.clone().powf_scalar(2.0).mean_dim(2);
            x / (variance + self.eps).sqrt().reshape([batch, tokens, 1])
        } else {
            let mean = x.clone().mean_dim(2);
            let centered = x.clone() - mean.reshape([batch, tokens, 1]);
            let variance = centered.clone().powf_scalar(2.0).mean_dim(2);
            centered / (variance + self.eps).sqrt().reshape([batch, tokens, 1])
        };
        let scaled = normalized * self.weight.clone().reshape([1, 1, dim]);
        scaled + self.bias.clone().reshape([1, 1, dim])
    }
}

#[derive(Clone)]
pub struct Mlp<B: Backend> {
    fc1_weight: Tensor<B, 2>,
    fc1_bias: Tensor<B, 1>,
    fc2_weight: Tensor<B, 2>,
    fc2_bias: Tensor<B, 1>,
}

impl<B: Backend> Mlp<B> {
    pub fn new(device: &B::Device, dim: usize, hidden_dim: usize) -> Self {
        Self {
            fc1_weight: Tensor::<B, 2>::random(
                [dim, hidden_dim],
                Distribution::Normal(0.0, 0.02),
                device,
            ),
            fc1_bias: Tensor::<B, 1>::zeros([hidden_dim], device),
            fc2_weight: Tensor::<B, 2>::random(
                [hidden_dim, dim],
                Distribution::Normal(0.0, 0.02),
                device,
            ),
            fc2_bias: Tensor::<B, 1>::zeros([dim], device),
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let batch = x.shape().dims[0];
        let tokens = x.shape().dims[1];
        let dim = x.shape().dims[2];
        let flat = x.reshape([batch * tokens, dim]);
        let hidden = activation::gelu(
            flat.matmul(self.fc1_weight.clone())
                + self
                    .fc1_bias
                    .clone()
                    .reshape([1, self.fc1_bias.shape().dims[0]]),
        );
        let out = hidden.matmul(self.fc2_weight.clone())
            + self
                .fc2_bias
                .clone()
                .reshape([1, self.fc2_bias.shape().dims[0]]);
        out.reshape([batch, tokens, dim])
    }
}

#[derive(Clone)]
pub struct Attention<B: Backend> {
    q_proj: Tensor<B, 2>,
    k_proj: Tensor<B, 2>,
    v_proj: Tensor<B, 2>,
    q_proj_bias: Tensor<B, 1>,
    k_proj_bias: Tensor<B, 1>,
    v_proj_bias: Tensor<B, 1>,
    out_proj: Tensor<B, 2>,
    out_bias: Tensor<B, 1>,
    qkv_weight: Tensor<B, 2>,
    qkv_bias: Tensor<B, 1>,
    proj_weight: Tensor<B, 2>,
    proj_bias: Tensor<B, 1>,
    num_heads: usize,
}

impl<B: Backend> Attention<B> {
    pub fn new(device: &B::Device, dim: usize, num_heads: usize) -> Self {
        Self {
            q_proj: Tensor::<B, 2>::random([dim, dim], Distribution::Normal(0.0, 0.02), device),
            k_proj: Tensor::<B, 2>::random([dim, dim], Distribution::Normal(0.0, 0.02), device),
            v_proj: Tensor::<B, 2>::random([dim, dim], Distribution::Normal(0.0, 0.02), device),
            q_proj_bias: Tensor::<B, 1>::zeros([dim], device),
            k_proj_bias: Tensor::<B, 1>::zeros([dim], device),
            v_proj_bias: Tensor::<B, 1>::zeros([dim], device),
            out_proj: Tensor::<B, 2>::random([dim, dim], Distribution::Normal(0.0, 0.02), device),
            out_bias: Tensor::<B, 1>::zeros([dim], device),
            qkv_weight: Tensor::<B, 2>::random(
                [dim, 3 * dim],
                Distribution::Normal(0.0, 0.02),
                device,
            ),
            qkv_bias: Tensor::<B, 1>::zeros([3 * dim], device),
            proj_weight: Tensor::<B, 2>::random(
                [dim, dim],
                Distribution::Normal(0.0, 0.02),
                device,
            ),
            proj_bias: Tensor::<B, 1>::zeros([dim], device),
            num_heads,
        }
    }

    fn sync_from_qkv(&mut self) {
        let dim = self.q_proj.shape().dims[0];
        if self.qkv_weight.shape().dims.len() == 2
            && self.qkv_weight.shape().dims[0] == dim
            && self.qkv_weight.shape().dims[1] == 3 * dim
        {
            let q_weight = self.qkv_weight.clone().slice([0..dim, 0..dim]);
            let k_weight = self.qkv_weight.clone().slice([0..dim, dim..2 * dim]);
            let v_weight = self.qkv_weight.clone().slice([0..dim, 2 * dim..3 * dim]);
            self.q_proj = q_weight;
            self.k_proj = k_weight;
            self.v_proj = v_weight;
            self.q_proj_bias = self.qkv_bias.clone().slice([0..dim]);
            self.k_proj_bias = self.qkv_bias.clone().slice([dim..2 * dim]);
            self.v_proj_bias = self.qkv_bias.clone().slice([2 * dim..3 * dim]);
        }
        if self.proj_weight.shape().dims.len() == 2
            && self.proj_weight.shape().dims[0] == dim
            && self.proj_weight.shape().dims[1] == dim
        {
            self.out_proj = self.proj_weight.clone();
            self.out_bias = self.proj_bias.clone();
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        self.forward_with_rope(x, 0, 0, 0, 100.0)
    }

    fn forward_with_rope(
        &self,
        x: Tensor<B, 3>,
        grid_h: usize,
        grid_w: usize,
        prefix_tokens: usize,
        rope_base: f32,
    ) -> Tensor<B, 3> {
        let batch = x.shape().dims[0];
        let tokens = x.shape().dims[1];
        let dim = x.shape().dims[2];
        assert_eq!(
            dim % self.num_heads,
            0,
            "embedding dimension must divide evenly across heads"
        );
        let head_dim = dim / self.num_heads;
        if grid_h > 0 && grid_w > 0 {
            assert_eq!(
                head_dim % 4,
                0,
                "2D rotary embeddings require head dimension divisible by four"
            );
        }

        let flat = x.clone().reshape([batch * tokens, dim]);
        let q = (flat.clone().matmul(self.q_proj.clone())
            + self.q_proj_bias.clone().reshape([1, dim]))
        .reshape([batch, tokens, self.num_heads, head_dim]);
        let k = (flat.clone().matmul(self.k_proj.clone())
            + self.k_proj_bias.clone().reshape([1, dim]))
        .reshape([batch, tokens, self.num_heads, head_dim]);
        let v = (flat.matmul(self.v_proj.clone()) + self.v_proj_bias.clone().reshape([1, dim]))
            .reshape([batch, tokens, self.num_heads, head_dim]);

        let q = q.permute([0, 2, 1, 3]);
        let k = k.permute([0, 2, 1, 3]);
        let v = v.permute([0, 2, 1, 3]);
        let (q, k) = if grid_h > 0 && grid_w > 0 {
            (
                apply_rotary_embedding(q, grid_h, grid_w, prefix_tokens, rope_base),
                apply_rotary_embedding(k, grid_h, grid_w, prefix_tokens, rope_base),
            )
        } else {
            (q, k)
        };

        let scores = q.matmul(k.permute([0, 1, 3, 2])) / (head_dim as f32).sqrt();
        let weights = burn::tensor::activation::softmax(scores, 3);
        let context = weights.matmul(v);
        let context = context.permute([0, 2, 1, 3]).reshape([batch, tokens, dim]);
        let context_flat = context.clone().reshape([batch * tokens, dim]);
        let out = context_flat
            .matmul(self.out_proj.clone())
            .reshape([batch, tokens, dim])
            + self.out_bias.clone().reshape([1, 1, dim]);
        out
    }
}

fn apply_rotary_embedding<B: Backend>(
    x: Tensor<B, 4>,
    grid_h: usize,
    grid_w: usize,
    prefix_tokens: usize,
    base: f32,
) -> Tensor<B, 4> {
    let dims = x.shape().dims;
    let (batch, heads, tokens, head_dim) = (dims[0], dims[1], dims[2], dims[3]);
    let patch_count = grid_h * grid_w;
    let pairs = head_dim / 2;
    let axis_pairs = pairs / 2;
    assert_eq!(tokens, prefix_tokens + patch_count);
    assert!(axis_pairs > 0);

    let mut cos_values = Vec::with_capacity(patch_count * pairs);
    let mut sin_values = Vec::with_capacity(patch_count * pairs);
    for row in 0..grid_h {
        for col in 0..grid_w {
            for pair in 0..pairs {
                let (coordinate, frequency_index) = if pair < axis_pairs {
                    (row as f32, pair)
                } else {
                    (col as f32, pair - axis_pairs)
                };
                let frequency = base.powf(-(frequency_index as f32) / axis_pairs as f32);
                let angle = coordinate * frequency;
                cos_values.push(angle.cos());
                sin_values.push(angle.sin());
            }
        }
    }

    let cos = Tensor::<B, 3>::from_data(
        TensorData::new(cos_values, [1, patch_count, pairs]),
        &x.device(),
    )
    .reshape([1, 1, patch_count, pairs]);
    let sin = Tensor::<B, 3>::from_data(
        TensorData::new(sin_values, [1, patch_count, pairs]),
        &x.device(),
    )
    .reshape([1, 1, patch_count, pairs]);

    let patches = x
        .clone()
        .slice([0..batch, 0..heads, prefix_tokens..tokens, 0..head_dim]);
    let paired = patches.reshape([batch, heads, patch_count, pairs, 2]);
    let even = paired
        .clone()
        .slice([0..batch, 0..heads, 0..patch_count, 0..pairs, 0..1])
        .reshape([batch, heads, patch_count, pairs]);
    let odd = paired
        .slice([0..batch, 0..heads, 0..patch_count, 0..pairs, 1..2])
        .reshape([batch, heads, patch_count, pairs]);
    let rotated_even = even.clone() * cos.clone() - odd.clone() * sin.clone();
    let rotated_odd = even * sin + odd * cos;
    let rotated = Tensor::cat(
        vec![
            rotated_even.reshape([batch, heads, patch_count, pairs, 1]),
            rotated_odd.reshape([batch, heads, patch_count, pairs, 1]),
        ],
        4,
    )
    .reshape([batch, heads, patch_count, head_dim]);

    let prefix = x.slice([0..batch, 0..heads, 0..prefix_tokens, 0..head_dim]);
    Tensor::cat(vec![prefix, rotated], 2)
}

#[derive(Clone)]
pub struct TransformerBlock<B: Backend> {
    norm1: LayerNorm<B>,
    attn: Attention<B>,
    norm2: LayerNorm<B>,
    mlp: Mlp<B>,
}

impl<B: Backend> TransformerBlock<B> {
    pub fn new(device: &B::Device, dim: usize, num_heads: usize, mlp_ratio: usize) -> Self {
        Self::new_with_hidden_dim(device, dim, num_heads, dim * mlp_ratio)
    }

    fn new_with_hidden_dim(
        device: &B::Device,
        dim: usize,
        num_heads: usize,
        hidden_dim: usize,
    ) -> Self {
        Self {
            norm1: LayerNorm::new(device, dim),
            attn: Attention::new(device, dim, num_heads),
            norm2: LayerNorm::new(device, dim),
            mlp: Mlp::new(device, dim, hidden_dim),
        }
    }

    fn set_rms_norm(&mut self, enabled: bool) {
        self.norm1.rms = enabled;
        self.norm2.rms = enabled;
    }

    fn set_norm_eps(&mut self, eps: f32) {
        self.norm1.eps = eps;
        self.norm2.eps = eps;
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        self.forward_with_rope(x, 0, 0, 0, 100.0)
    }

    fn forward_with_rope(
        &self,
        x: Tensor<B, 3>,
        grid_h: usize,
        grid_w: usize,
        prefix_tokens: usize,
        rope_base: f32,
    ) -> Tensor<B, 3> {
        let attn_out = self.attn.forward_with_rope(
            self.norm1.forward(x.clone()),
            grid_h,
            grid_w,
            prefix_tokens,
            rope_base,
        );
        let x = x + attn_out;
        let mlp_out = self.mlp.forward(self.norm2.forward(x.clone()));
        x + mlp_out
    }
}

#[derive(Clone)]
pub struct PatchEmbed<B: Backend> {
    proj_weight: Tensor<B, 2>,
    proj_bias: Tensor<B, 1>,
    patch_size: usize,
    in_channels: usize,
}

impl<B: Backend> PatchEmbed<B> {
    pub fn new(
        device: &B::Device,
        _img_size: usize,
        patch_size: usize,
        in_channels: usize,
        embed_dim: usize,
    ) -> Self {
        assert!(patch_size > 0, "patch size must be greater than zero");
        let patch_dim = in_channels * patch_size * patch_size;
        Self {
            proj_weight: Tensor::<B, 2>::random(
                [patch_dim, embed_dim],
                Distribution::Normal(0.0, 0.02),
                device,
            ),
            proj_bias: Tensor::<B, 1>::zeros([embed_dim], device),
            patch_size,
            in_channels,
        }
    }

    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 3> {
        let batch = x.shape().dims[0];
        assert_eq!(
            x.shape().dims[1],
            self.in_channels,
            "input channel count does not match patch embedding"
        );
        let grid_h = x.shape().dims[2] / self.patch_size;
        let grid_w = x.shape().dims[3] / self.patch_size;
        assert!(
            grid_h > 0 && grid_w > 0,
            "input image must be at least one patch in each dimension"
        );
        assert_eq!(
            x.shape().dims[2] % self.patch_size,
            0,
            "image height must be divisible by patch size"
        );
        assert_eq!(
            x.shape().dims[3] % self.patch_size,
            0,
            "image width must be divisible by patch size"
        );
        let patch_dim = self.in_channels * self.patch_size * self.patch_size;

        let x = x.reshape([
            batch,
            self.in_channels,
            grid_h,
            self.patch_size,
            grid_w,
            self.patch_size,
        ]);
        let x = x.permute([0, 2, 4, 1, 3, 5]);
        let x = x.reshape([batch * grid_h * grid_w, patch_dim]);
        let out = x.matmul(self.proj_weight.clone())
            + self
                .proj_bias
                .clone()
                .reshape([1, self.proj_bias.shape().dims[0]]);
        let dim = out.shape().dims[1];
        out.reshape([batch, grid_h * grid_w, dim])
    }
}

#[derive(Clone)]
pub struct VisionTransformerOutput<B: Backend> {
    pub x_norm_clstoken: Tensor<B, 2>,
    pub x_storage_tokens: Tensor<B, 3>,
    pub x_norm_patchtokens: Tensor<B, 3>,
    pub x_prenorm: Tensor<B, 3>,
    pub masks: Option<Tensor<B, 2, Bool>>,
}

#[derive(Clone)]
pub struct VisionTransformer<B: Backend> {
    patch_embed: PatchEmbed<B>,
    cls_token: Tensor<B, 3>,
    storage_tokens: Tensor<B, 3>,
    mask_token: Tensor<B, 2>,
    blocks: Vec<TransformerBlock<B>>,
    norm: LayerNorm<B>,
    n_storage_tokens: usize,
    rope_base: f32,
}

impl<B: Backend> VisionTransformer<B> {
    pub fn new(
        device: &B::Device,
        img_size: usize,
        patch_size: usize,
        in_channels: usize,
        embed_dim: usize,
        depth: usize,
        num_heads: usize,
        mlp_ratio: usize,
    ) -> Self {
        Self::new_with_ffn_ratio(
            device,
            img_size,
            patch_size,
            in_channels,
            embed_dim,
            depth,
            num_heads,
            mlp_ratio as f32,
        )
    }

    pub fn new_with_ffn_ratio(
        device: &B::Device,
        img_size: usize,
        patch_size: usize,
        in_channels: usize,
        embed_dim: usize,
        depth: usize,
        num_heads: usize,
        ffn_ratio: f32,
    ) -> Self {
        assert!(patch_size > 0, "patch size must be greater than zero");
        assert!(
            ffn_ratio.is_finite() && ffn_ratio > 0.0,
            "FFN ratio must be positive and finite"
        );
        let patch_embed = PatchEmbed::new(device, img_size, patch_size, in_channels, embed_dim);
        assert!(
            num_heads > 0 && embed_dim % num_heads == 0,
            "embedding dimension must divide evenly across heads"
        );
        let hidden_dim = (embed_dim as f32 * ffn_ratio) as usize;
        assert!(
            hidden_dim > 0,
            "FFN hidden dimension must be greater than zero"
        );
        let cls_token =
            Tensor::<B, 3>::random([1, 1, embed_dim], Distribution::Normal(0.0, 0.02), device);
        let storage_tokens = Tensor::<B, 3>::zeros([1, 0, embed_dim], device);
        let mask_token = Tensor::<B, 2>::zeros([1, embed_dim], device);
        let mut blocks = Vec::new();
        for _ in 0..depth {
            blocks.push(TransformerBlock::new_with_hidden_dim(
                device, embed_dim, num_heads, hidden_dim,
            ));
        }
        Self {
            patch_embed,
            cls_token,
            storage_tokens,
            blocks,
            norm: LayerNorm::new(device, embed_dim),
            mask_token,
            n_storage_tokens: 0,
            rope_base: 100.0,
        }
    }

    pub fn with_storage_tokens(mut self, device: &B::Device, count: usize) -> Self {
        let embed_dim = self.cls_token.shape().dims[2];
        self.storage_tokens = Tensor::<B, 3>::random(
            [1, count, embed_dim],
            Distribution::Normal(0.0, 0.02),
            device,
        );
        self.n_storage_tokens = count;
        self
    }

    pub fn with_rope_base(mut self, base: f32) -> Self {
        assert!(base > 0.0, "RoPE base must be positive");
        self.rope_base = base;
        self
    }

    pub fn with_rms_norm(mut self) -> Self {
        self.norm.rms = true;
        for block in &mut self.blocks {
            block.set_rms_norm(true);
        }
        self
    }

    pub fn with_norm_eps(mut self, eps: f32) -> Self {
        assert!(
            eps.is_finite() && eps > 0.0,
            "normalization epsilon must be positive and finite"
        );
        self.norm.eps = eps;
        for block in &mut self.blocks {
            block.set_norm_eps(eps);
        }
        self
    }

    pub fn prepare_tokens_with_masks(&self, x: Tensor<B, 4>) -> Tensor<B, 3> {
        self.prepare_tokens(x, None).0
    }

    pub fn prepare_tokens(
        &self,
        x: Tensor<B, 4>,
        masks: Option<Tensor<B, 2, Bool>>,
    ) -> (Tensor<B, 3>, (usize, usize)) {
        let input_height = x.shape().dims[2];
        let input_width = x.shape().dims[3];
        let patch_tokens = self.patch_embed.forward(x);
        let batch = patch_tokens.shape().dims[0];
        let dim = self.cls_token.shape().dims[2];
        let patch_count = patch_tokens.shape().dims[1];
        let patch_tokens = if let Some(mask) = masks.as_ref() {
            assert_eq!(
                mask.shape().dims,
                vec![batch, patch_count],
                "mask must have shape [batch, number_of_patches]"
            );
            patch_tokens.mask_where(
                mask.clone()
                    .reshape([batch, patch_count, 1])
                    .repeat(&[1, 1, dim]),
                self.mask_token
                    .clone()
                    .reshape([1, 1, dim])
                    .repeat(&[batch, patch_count, 1]),
            )
        } else {
            patch_tokens
        };
        let cls_tokens = self.cls_token.clone().repeat(&[batch, 1, 1]);
        let storage_tokens = self.storage_tokens.clone().repeat(&[batch, 1, 1]);
        let tokens = Tensor::cat(vec![cls_tokens, storage_tokens, patch_tokens], 1);
        (
            tokens,
            (
                input_height / self.patch_embed.patch_size,
                input_width / self.patch_embed.patch_size,
            ),
        )
    }

    pub fn forward_features(&self, x: Tensor<B, 4>) -> VisionTransformerOutput<B> {
        self.forward_features_with_masks(x, None)
    }

    pub fn forward_features_with_masks(
        &self,
        x: Tensor<B, 4>,
        masks: Option<Tensor<B, 2, Bool>>,
    ) -> VisionTransformerOutput<B> {
        let batch = x.shape().dims[0];
        let dim = self.cls_token.shape().dims[2];
        let (mut current, (grid_h, grid_w)) = self.prepare_tokens(x, masks.clone());
        let prefix_tokens = self.n_storage_tokens + 1;

        for block in &self.blocks {
            current =
                block.forward_with_rope(current, grid_h, grid_w, prefix_tokens, self.rope_base);
        }

        let x_prenorm = current.clone();
        let x_norm = self.norm.forward(current);
        let x_norm_clstoken = x_norm
            .clone()
            .slice([0..batch, 0..1, 0..dim])
            .reshape([batch, dim]);
        let x_storage_tokens = if self.n_storage_tokens == 0 {
            Tensor::<B, 3>::zeros([batch, 0, dim], &x_norm.device())
        } else {
            x_norm.clone().slice([0..batch, 1..prefix_tokens, 0..dim])
        };
        let x_norm_patchtokens = x_norm.slice([
            0..batch,
            prefix_tokens..prefix_tokens + grid_h * grid_w,
            0..dim,
        ]);

        VisionTransformerOutput {
            x_norm_clstoken,
            x_storage_tokens,
            x_norm_patchtokens,
            x_prenorm,
            masks,
        }
    }

    pub fn forward_features_list(
        &self,
        images: Vec<Tensor<B, 4>>,
        masks: Vec<Option<Tensor<B, 2, Bool>>>,
    ) -> Vec<VisionTransformerOutput<B>> {
        assert_eq!(
            images.len(),
            masks.len(),
            "each image batch must have a corresponding mask entry"
        );
        images
            .into_iter()
            .zip(masks)
            .map(|(image, mask)| self.forward_features_with_masks(image, mask))
            .collect()
    }

    pub fn get_intermediate_layers(
        &self,
        x: Tensor<B, 4>,
        block_indices: &[usize],
        normalize: bool,
    ) -> Vec<Tensor<B, 3>> {
        assert!(
            block_indices.iter().all(|&index| index < self.blocks.len()),
            "intermediate block index is out of range"
        );
        let (mut current, (grid_h, grid_w)) = self.prepare_tokens(x, None);
        let mut output = Vec::with_capacity(block_indices.len());
        for (index, block) in self.blocks.iter().enumerate() {
            current = block.forward_with_rope(
                current,
                grid_h,
                grid_w,
                self.n_storage_tokens + 1,
                self.rope_base,
            );
            if block_indices.contains(&index) {
                output.push(if normalize {
                    self.norm.forward(current.clone())
                } else {
                    current.clone()
                });
            }
        }
        output
    }

    pub fn load_from_state_dict(
        &mut self,
        tensors_1d: &HashMap<String, Tensor<B, 1>>,
        tensors_2d: &HashMap<String, Tensor<B, 2>>,
        tensors_3d: &HashMap<String, Tensor<B, 3>>,
        tensors_4d: &HashMap<String, Tensor<B, 4>>,
    ) {
        if let Some(weight) = tensors_2d.get("patch_embed.proj.weight") {
            self.patch_embed.proj_weight = weight.clone().permute([1, 0]);
        }
        if let Some(weight) = tensors_4d.get("patch_embed.proj.weight") {
            let patch_dim = self.patch_embed.in_channels
                * self.patch_embed.patch_size
                * self.patch_embed.patch_size;
            let embed_dim = self.patch_embed.proj_bias.shape().dims[0];
            self.patch_embed.proj_weight = weight
                .clone()
                .reshape([embed_dim, patch_dim])
                .permute([1, 0]);
        }
        if let Some(bias) = tensors_1d.get("patch_embed.proj.bias") {
            self.patch_embed.proj_bias = bias.clone();
        }
        if let Some(token) = tensors_3d.get("cls_token") {
            self.cls_token = token.clone();
        }
        if let Some(token) = tensors_2d.get("cls_token") {
            self.cls_token = token
                .clone()
                .reshape([1, 1, self.cls_token.shape().dims[2]]);
        }
        if let Some(storage_tokens) = tensors_3d.get("storage_tokens") {
            assert_eq!(
                storage_tokens.shape().dims,
                self.storage_tokens.shape().dims,
                "storage token weights have incompatible shape"
            );
            self.storage_tokens = storage_tokens.clone();
        }
        if let Some(mask_token) = tensors_2d.get("mask_token") {
            self.mask_token = mask_token.clone();
        }
        if let Some(weight) = tensors_1d.get("norm.weight") {
            self.norm.weight = weight.clone();
        }
        if let Some(bias) = tensors_1d.get("norm.bias") {
            self.norm.bias = bias.clone();
        }

        for (idx, block) in self.blocks.iter_mut().enumerate() {
            let prefix = format!("blocks.{idx}.");
            if let Some(weight) = tensors_2d.get(&format!("{prefix}attn.qkv.weight")) {
                block.attn.qkv_weight = weight.clone().permute([1, 0]);
                block.attn.sync_from_qkv();
            }
            if let Some(weight) = tensors_2d.get(&format!("{prefix}attn.q_proj.weight")) {
                block.attn.q_proj = weight.clone().permute([1, 0]);
            }
            if let Some(weight) = tensors_2d.get(&format!("{prefix}attn.k_proj.weight")) {
                block.attn.k_proj = weight.clone().permute([1, 0]);
            }
            if let Some(weight) = tensors_2d.get(&format!("{prefix}attn.v_proj.weight")) {
                block.attn.v_proj = weight.clone().permute([1, 0]);
            }
            if let Some(weight) = tensors_2d.get(&format!("{prefix}attn.proj.weight")) {
                block.attn.proj_weight = weight.clone().permute([1, 0]);
                block.attn.out_proj = weight.clone().permute([1, 0]);
                block.attn.sync_from_qkv();
            }
            if let Some(bias) = tensors_1d.get(&format!("{prefix}attn.qkv.bias")) {
                block.attn.qkv_bias = bias.clone();
                block.attn.sync_from_qkv();
            }
            if let Some(bias) = tensors_1d.get(&format!("{prefix}attn.proj.bias")) {
                block.attn.proj_bias = bias.clone();
                block.attn.out_bias = bias.clone();
                block.attn.sync_from_qkv();
            }
            if let Some(bias) = tensors_1d.get(&format!("{prefix}attn.out_bias")) {
                block.attn.out_bias = bias.clone();
            }
            if let Some(weight) = tensors_1d.get(&format!("{prefix}norm1.weight")) {
                block.norm1.weight = weight.clone();
            }
            if let Some(bias) = tensors_1d.get(&format!("{prefix}norm1.bias")) {
                block.norm1.bias = bias.clone();
            }
            if let Some(weight) = tensors_1d.get(&format!("{prefix}norm2.weight")) {
                block.norm2.weight = weight.clone();
            }
            if let Some(bias) = tensors_1d.get(&format!("{prefix}norm2.bias")) {
                block.norm2.bias = bias.clone();
            }
            if let Some(weight) = tensors_2d.get(&format!("{prefix}mlp.fc1_weight")) {
                block.mlp.fc1_weight = weight.clone();
            }
            if let Some(weight) = tensors_2d.get(&format!("{prefix}mlp.fc1.weight")) {
                block.mlp.fc1_weight = weight.clone().permute([1, 0]);
            }
            if let Some(bias) = tensors_1d.get(&format!("{prefix}mlp.fc1_bias")) {
                block.mlp.fc1_bias = bias.clone();
            }
            if let Some(bias) = tensors_1d.get(&format!("{prefix}mlp.fc1.bias")) {
                block.mlp.fc1_bias = bias.clone();
            }
            if let Some(weight) = tensors_2d.get(&format!("{prefix}mlp.fc2_weight")) {
                block.mlp.fc2_weight = weight.clone();
            }
            if let Some(weight) = tensors_2d.get(&format!("{prefix}mlp.fc2.weight")) {
                block.mlp.fc2_weight = weight.clone().permute([1, 0]);
            }
            if let Some(bias) = tensors_1d.get(&format!("{prefix}mlp.fc2_bias")) {
                block.mlp.fc2_bias = bias.clone();
            }
            if let Some(bias) = tensors_1d.get(&format!("{prefix}mlp.fc2.bias")) {
                block.mlp.fc2_bias = bias.clone();
            }
        }
    }

    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        self.forward_features(x).x_norm_clstoken
    }
}

pub fn vit_small<B: Backend>(device: &B::Device, patch_size: usize) -> VisionTransformer<B> {
    VisionTransformer::new_with_ffn_ratio(device, 224, patch_size, 3, 384, 12, 6, 4.0)
        .with_rope_base(100.0)
}

pub fn vit_base<B: Backend>(device: &B::Device, patch_size: usize) -> VisionTransformer<B> {
    VisionTransformer::new_with_ffn_ratio(device, 224, patch_size, 3, 768, 12, 12, 4.0)
        .with_rope_base(100.0)
}

pub fn vit_large<B: Backend>(device: &B::Device, patch_size: usize) -> VisionTransformer<B> {
    VisionTransformer::new_with_ffn_ratio(device, 224, patch_size, 3, 1024, 24, 16, 4.0)
        .with_rope_base(100.0)
}

pub fn vit_so400m<B: Backend>(device: &B::Device, patch_size: usize) -> VisionTransformer<B> {
    VisionTransformer::new_with_ffn_ratio(device, 224, patch_size, 3, 1152, 27, 18, 3.7777778)
        .with_rope_base(100.0)
}

pub fn vit_huge2<B: Backend>(device: &B::Device, patch_size: usize) -> VisionTransformer<B> {
    VisionTransformer::new_with_ffn_ratio(device, 224, patch_size, 3, 1280, 32, 20, 4.0)
        .with_rope_base(100.0)
}

pub fn vit_giant2<B: Backend>(device: &B::Device, patch_size: usize) -> VisionTransformer<B> {
    VisionTransformer::new_with_ffn_ratio(device, 224, patch_size, 3, 1536, 40, 24, 4.0)
        .with_rope_base(100.0)
}

pub fn vit_7b<B: Backend>(device: &B::Device, patch_size: usize) -> VisionTransformer<B> {
    VisionTransformer::new_with_ffn_ratio(device, 224, patch_size, 3, 4096, 40, 32, 3.0)
        .with_rope_base(100.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::ndarray::NdArray;

    #[test]
    fn tiny_forward_pass_runs() {
        let device = Default::default();
        let model = VisionTransformer::<NdArray>::new(&device, 16, 16, 3, 8, 2, 2, 2);
        let input = Tensor::<NdArray, 4>::zeros([1, 3, 16, 16], &device);
        let output = model.forward(input);
        assert_eq!(output.shape().dims, vec![1, 8]);
    }

    #[test]
    fn initializes_mask_token_to_zero_like_dino() {
        let device = Default::default();
        let model = VisionTransformer::<NdArray>::new(&device, 16, 16, 3, 8, 1, 2, 2);

        assert_eq!(model.mask_token.shape().dims, vec![1, 8]);
        assert_eq!(model.mask_token.sum().into_scalar(), 0.0);
    }

    #[test]
    fn prepare_tokens_keeps_cls_token_first_like_dino() {
        let device = Default::default();
        let model = VisionTransformer::<NdArray>::new(&device, 16, 16, 3, 8, 1, 2, 2);
        let input = Tensor::<NdArray, 4>::zeros([1, 3, 16, 16], &device);

        let tokens = model.prepare_tokens_with_masks(input);
        assert_eq!(tokens.shape().dims, vec![1, 2, 8]);
        let cls_token = tokens.clone().slice([0..1, 0..1, 0..8]);
        assert_eq!(cls_token.shape().dims, vec![1, 1, 8]);
    }

    #[test]
    fn uses_dino_style_norm_eps_and_mlp_hidden_scale() {
        let device = Default::default();
        let model = VisionTransformer::<NdArray>::new(&device, 16, 16, 3, 8, 1, 2, 2);

        let norm_eps = model.norm.eps;
        assert_eq!(norm_eps, 1e-6);

        let mlp_hidden_dim = model.blocks[0].mlp.fc1_weight.shape().dims[1];
        assert_eq!(mlp_hidden_dim, 16);
    }

    #[test]
    fn supports_float_ffn_ratios_and_rms_normalization() {
        let device = Default::default();
        let model = VisionTransformer::<NdArray>::new_with_ffn_ratio(
            &device, 16, 16, 3, 12, 1, 3, 3.7777778,
        )
        .with_rms_norm()
        .with_norm_eps(1e-5);

        assert_eq!(model.blocks[0].mlp.fc1_weight.shape().dims[1], 45);
        assert!(model.norm.rms);
        assert_eq!(model.norm.eps, 1e-5);
    }

    #[test]
    fn applies_rotary_embedding_on_dynamic_patch_grids() {
        let device = Default::default();
        let model = VisionTransformer::<NdArray>::new(&device, 16, 16, 3, 8, 1, 2, 2);
        let input = Tensor::<NdArray, 4>::zeros([1, 3, 32, 32], &device);
        let output = model.forward_features(input);

        assert_eq!(output.x_norm_patchtokens.shape().dims, vec![1, 4, 8]);
    }

    #[test]
    fn patch_embed_flattens_to_expected_token_grid() {
        let device = Default::default();
        let patch_embed = PatchEmbed::<NdArray>::new(&device, 16, 16, 3, 8);
        let input = Tensor::<NdArray, 4>::zeros([1, 3, 16, 16], &device);
        let tokens = patch_embed.forward(input);

        assert_eq!(tokens.shape().dims, vec![1, 1, 8]);
    }

    #[test]
    fn prepare_tokens_matches_input_grid_for_larger_images() {
        let device = Default::default();
        let model = VisionTransformer::<NdArray>::new(&device, 16, 16, 3, 8, 1, 2, 2);
        let input = Tensor::<NdArray, 4>::zeros([1, 3, 32, 32], &device);
        let tokens = model.prepare_tokens_with_masks(input);

        assert_eq!(tokens.shape().dims, vec![1, 5, 8]);
    }

    #[test]
    fn replaces_masked_patches_and_returns_mask_metadata() {
        let device = Default::default();
        let mut model = VisionTransformer::<NdArray>::new(&device, 32, 16, 3, 8, 1, 2, 2);
        model.patch_embed.proj_bias = Tensor::<NdArray, 1>::ones([8], &device);
        let input = Tensor::<NdArray, 4>::zeros([1, 3, 32, 32], &device);
        let mask = Tensor::<NdArray, 2, Bool>::from_data([[true, false, false, true]], &device);

        let (tokens, _) = model.prepare_tokens(input.clone(), Some(mask.clone()));
        let masked_patches = tokens.clone().slice([0..1, 1..2, 0..8]);
        let unmasked_patch = tokens.slice([0..1, 2..3, 0..8]);
        assert_eq!(masked_patches.sum().into_scalar(), 0.0);
        assert_eq!(unmasked_patch.sum().into_scalar(), 8.0);

        let output = model.forward_features_with_masks(input, Some(mask));

        assert_eq!(output.x_norm_patchtokens.shape().dims, vec![1, 4, 8]);
        assert_eq!(output.masks.unwrap().shape().dims, vec![1, 4]);
    }

    #[test]
    fn prepends_storage_tokens_before_patch_tokens() {
        let device = Default::default();
        let model = VisionTransformer::<NdArray>::new(&device, 16, 16, 3, 8, 1, 2, 2)
            .with_storage_tokens(&device, 2);
        let input = Tensor::<NdArray, 4>::zeros([1, 3, 16, 16], &device);

        let output = model.forward_features(input);

        assert_eq!(output.x_prenorm.shape().dims, vec![1, 4, 8]);
        assert_eq!(output.x_storage_tokens.shape().dims, vec![1, 2, 8]);
        assert_eq!(output.x_norm_patchtokens.shape().dims, vec![1, 1, 8]);
    }

    #[test]
    fn attention_uses_single_qkv_projection_like_dino() {
        let device = Default::default();
        let model = VisionTransformer::<NdArray>::new(&device, 16, 16, 3, 8, 1, 2, 2);
        let input = Tensor::<NdArray, 4>::zeros([1, 3, 16, 16], &device);
        let tokens = model.prepare_tokens_with_masks(input);
        let output = model.blocks[0].attn.forward(tokens);

        assert_eq!(output.shape().dims, vec![1, 2, 8]);
    }

    #[test]
    fn transformer_block_preserves_residual_shape_like_dino() {
        let device = Default::default();
        let block = TransformerBlock::<NdArray>::new(&device, 8, 2, 2);
        let input = Tensor::<NdArray, 3>::zeros([1, 2, 8], &device);
        let output = block.forward(input);

        assert_eq!(output.shape().dims, vec![1, 2, 8]);
    }

    #[test]
    fn state_dict_loading_updates_expected_weights() {
        let device = Default::default();
        let mut model = VisionTransformer::<NdArray>::new(&device, 16, 16, 3, 8, 1, 2, 2);

        let mut one_d = HashMap::new();
        let mut two_d = HashMap::new();
        let three_d = HashMap::new();

        one_d.insert(
            "patch_embed.proj.bias".into(),
            Tensor::<NdArray, 1>::ones([8], &device),
        );
        one_d.insert("norm.bias".into(), Tensor::<NdArray, 1>::ones([8], &device));
        two_d.insert(
            "patch_embed.proj.weight".into(),
            Tensor::<NdArray, 2>::ones([8, 3 * 16 * 16], &device),
        );
        two_d.insert(
            "cls_token".into(),
            Tensor::<NdArray, 2>::ones([1, 8], &device),
        );

        model.load_from_state_dict(&one_d, &two_d, &three_d, &HashMap::new());

        assert_eq!(model.patch_embed.proj_bias.shape().dims, vec![8]);
        assert_eq!(model.cls_token.shape().dims, vec![1, 1, 8]);
        assert_eq!(
            model.patch_embed.proj_weight.shape().dims,
            vec![3 * 16 * 16, 8]
        );
    }

    #[test]
    fn state_dict_loading_supports_dino_style_attention_projections() {
        let device = Default::default();
        let mut model = VisionTransformer::<NdArray>::new(&device, 16, 16, 3, 8, 1, 2, 2);

        let mut one_d = HashMap::new();
        let mut two_d = HashMap::new();
        let three_d = HashMap::new();

        one_d.insert(
            "blocks.0.attn.qkv.bias".into(),
            Tensor::<NdArray, 1>::ones([24], &device),
        );
        one_d.insert(
            "blocks.0.attn.proj.bias".into(),
            Tensor::<NdArray, 1>::ones([8], &device),
        );
        two_d.insert(
            "blocks.0.attn.qkv.weight".into(),
            Tensor::<NdArray, 2>::ones([24, 8], &device),
        );
        two_d.insert(
            "blocks.0.attn.proj.weight".into(),
            Tensor::<NdArray, 2>::ones([8, 8], &device),
        );

        model.load_from_state_dict(&one_d, &two_d, &three_d, &HashMap::new());

        assert_eq!(model.blocks[0].attn.qkv_weight.shape().dims, vec![8, 24]);
        assert_eq!(model.blocks[0].attn.qkv_bias.shape().dims, vec![24]);
        assert_eq!(model.blocks[0].attn.proj_weight.shape().dims, vec![8, 8]);
        assert_eq!(model.blocks[0].attn.proj_bias.shape().dims, vec![8]);
    }

    #[test]
    fn state_dict_loading_supports_dino_style_patch_and_cls_tensors() {
        let device = Default::default();
        let mut model = VisionTransformer::<NdArray>::new(&device, 16, 16, 3, 8, 1, 2, 2);

        let mut one_d = HashMap::new();
        let mut two_d = HashMap::new();
        let mut three_d = HashMap::new();
        let mut four_d = HashMap::new();

        one_d.insert(
            "patch_embed.proj.bias".into(),
            Tensor::<NdArray, 1>::ones([8], &device),
        );
        two_d.insert(
            "patch_embed.proj.weight".into(),
            Tensor::<NdArray, 2>::ones([8, 3 * 16 * 16], &device),
        );
        three_d.insert(
            "cls_token".into(),
            Tensor::<NdArray, 3>::ones([1, 1, 8], &device),
        );
        four_d.insert(
            "patch_embed.proj.weight".into(),
            Tensor::<NdArray, 4>::ones([8, 3, 16, 16], &device),
        );

        model.load_from_state_dict(&one_d, &two_d, &three_d, &four_d);

        assert_eq!(
            model.patch_embed.proj_weight.shape().dims,
            vec![3 * 16 * 16, 8]
        );
        assert_eq!(model.cls_token.shape().dims, vec![1, 1, 8]);
    }
}
