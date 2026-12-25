# TransArch: Hardware-Aware Architecture Transfer for Foundation Models

Modern large language models are increasingly bottlenecked by communication rather than computation on today's hardware. **TransArch** is a collection of research projects that design hardware-friendly model architectures and migrate existing pre-trained models into these new architectures with minimal performance loss.

## 📦 Projects

| Project | Venue | Description | Paper |
|---------|-------|-------------|-------|
| **TransMLA** | NeurIPS 2025 Spotlight | Convert GQA models (LLaMA, Qwen, Mixtral, …) to DeepSeek-MLA with full Absorb compatibility and up to 10.6× inference speedup | [arXiv](https://arxiv.org/abs/2502.07864) |
| **TPLA** | ASPLOS 2026 | Tensor Parallel Latent Attention — partitions latent representations across devices, achieving 1.79×/1.93× speedup on DeepSeek-V3/Kimi-K2 | [arXiv](https://arxiv.org/abs/2508.15881) |

## 📰 News

- [2026.02] 🎉 TransMLA is adopted by Ant Group's latest 1T model [Ling-2.5-1T](https://huggingface.co/inclusionAI/Ling-2.5-1T)! This demonstrates the robust scalability of TransMLA in ultra-large-scale LLMs.
- [2025.11] TPLA accepted at ASPLOS 2026 (Summer cycle).
- [2025.09] TransMLA accepted at NeurIPS 2025 (Spotlight, Top 3.19%).

## 📋 To-Do

- [ ] Release TPLA code

## 📚 Citation

If you find our work useful, please cite the relevant paper(s):

```bibtex
@inproceedings{meng2025transmla,
  title={TransMLA: Multi-head Latent Attention Is All You Need},
  author={Meng, Fanxu and Tang, Pingzhi and Tang, Xiaojuan and Yao, Zengwei and Sun, Xing and Zhang, Muhan},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2025}
}

@inproceedings{tang2026tpla,
  title={TPLA: Tensor Parallel Latent Attention for Efficient Disaggregated Prefill and Decode Inference},
  author={Tang, Xiaojuan and Meng, Fanxu and Tang, Pingzhi and Wang, Yuxuan and Yin, Di and Sun, Xing and Zhang, Muhan},
  booktitle={International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)},
  year={2026}
}
```

## ⭐ Star History

[![Star History Chart](https://star-history.dera.page/svg?repos=MuLabPKU/TransArch&type=date&legend=top-left)](https://star-history.dera.page/#MuLabPKU/TransArch&type=date&legend=top-left)
