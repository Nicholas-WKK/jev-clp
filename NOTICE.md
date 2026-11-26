# Third-party components and release scope

The model uses the Qwen3.5 architecture through Hugging Face Transformers;
the evaluation interface and scorers are supplied by apolinario/decision-index
(MIT). PyTorch, Transformers and other dependencies retain their upstream licenses.
The custom WeMMEmbedding class is retained from the experiment checkpoint.
No benchmark images, training data, optimizer states or third-party library source
trees are included. Dependency licenses remain available in their distributions.

The local pretrained checkpoint and the fine-tuning checkpoint are internal
artifacts. The checkpoint architecture alone is not proof of a particular public
base-model revision or license. The company review must cover the upstream model
and training-data rights already applicable to these artifacts; this packaging
does not confer any new rights to third-party material.
