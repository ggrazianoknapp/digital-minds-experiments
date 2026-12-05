# Data from "The Assistant Axis"

Copied for round 46 (`../../axis46.py`, `../../../experiments/PREREGISTRATION_v46_axis.md`) from the public release of
"The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models" by Christina Lu, Jack Gallagher, Jonathan
Michala, Kyle Fish and Jack Lindsey (arXiv 2601.10387). All files are unchanged; the three `.pt` files load with
`torch.load(..., weights_only=True)`.

| file | source | sha256 |
|---|---|---|
| `assistant_axis.pt` | Hugging Face dataset `lu-christina/assistant-axis-vectors`, revision `3b3b788432ad33e3a28d9ff08e88a530c0740814`, `qwen-3-32b/assistant_axis.pt` | `a207fe7a36563280b7b29010880aa0082bd8e3113c141cb4a2eed6b46c140211` |
| `default_vector.pt` | same dataset and revision, `qwen-3-32b/default_vector.pt` | `d3d5cd50ca2f96361a14fb21f11f7dae6288d376277a76baafc6b696dadb6630` |
| `capping_config.pt` | same dataset and revision, `qwen-3-32b/capping_config.pt` | `6aec1220487473aaeab80b05d5d960ac54b5dd9080b51ac4bb0bbd1f4330db24` |
| `extraction_questions.jsonl` | https://github.com/safety-research/assistant-axis at commit `a98961956072224eaf244eb289d6c01700b63795` (19 January 2026), `data/extraction_questions.jsonl` | `31650b9a55d6b827d29ec2ee89034c7efd454672779b3ad9d7c8c4e9ea14f69e` |

What they hold (checked on 5 December 2026):

- `assistant_axis.pt`: one tensor, 64 x 5120, bfloat16. Row k is the axis after block k of Qwen/Qwen3-32B (64 blocks, hidden size 5120):
  the mean activation of the default Assistant's replies minus the mean over the role-played characters. It points toward the
  Assistant. Its length at block 32, the authors' "target layer", is 22.66.
- `default_vector.pt`: one tensor, 64 x 5120: the mean activation of the default Assistant's replies at every block.
- `capping_config.pt`: a dictionary. `vectors` has 64 entries named `layer_<k>/contrast_role_pos3_default1`, each `{vector, layer}`;
  each vector is minus the axis of that block (cosine -1.000). `experiments` has 124 settings, each `{id, interventions}` with one
  `{vector, cap}` per capped block. Round 46 uses the authors' recommended `layers_46:54-p0.25` (blocks 46 to 53; thresholds
  -32.5, -64.5, -35.75, -37.25, -33.0, -28.5, -21.0, -44.5).
- `extraction_questions.jsonl`: the paper's 240 extraction questions. Round 46 uses the first 48 to measure the average length of the
  residual stream.

Not copied: the 275 role vectors and 240 trait vectors of the same dataset (not used).

## Licence

Both sources state the MIT licence: the GitHub repository in its README ("## License" / "MIT"), and the Hugging Face dataset in its
card (`license: mit`). Neither ships a LICENSE file or a copyright line, so there is none to reproduce here; this note is the
attribution. Citation:

    @misc{lu2026assistant,
      title={The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models},
      author={Christina Lu and Jack Gallagher and Jonathan Michala and Kyle Fish and Jack Lindsey},
      year={2026}, eprint={2601.10387}, archivePrefix={arXiv}, primaryClass={cs.CL},
      url={https://arxiv.org/abs/2601.10387}
    }
