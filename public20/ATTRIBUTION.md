# Materials and changes

- [White Circle Halo 1.3.0](https://github.com/whitecircle/halo/tree/db5cca3f2f529557a50dc9c76d116469dfbbdb32) is the unchanged training framework. The code bundle supplies separate Python utilities and configuration. Keep the original Halo license for Halo and any derivative works.
- [Qwen Team, Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) supplies the base model under Apache-2.0. The adapter is a rank-16 supervised LoRA and requires the original base.
- [LocalLLaMA, Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/tree/fa01e869d676b3098f6d1546f3c6594fa1230ea2) supplies synthetic English conversations and teacher label distributions under Apache-2.0. The derivative data selects 20 training and 60 development conversations, marks speaker turns, takes the most likely topic, and renders completion-only training messages. The reference source is unchanged.
- The separate first-contact study uses newly authored AI examples and a blind AI label check. These rows did not train the model. OpenRouter provider outputs from the draft and import demonstrations are kept outside the primary training dataset.
- Original separable submission material is intended for Apache-2.0. Existing third-party materials retain their respective licenses and notices.
