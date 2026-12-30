# Research log: SAE transfer test

## 2026-12-30: First swap through the recipient's SAE

**Setup** (`transfer.ipynb`)

- Donor: SmolLM2-360M, layer 13. Recipient: Qwen2.5-0.5B, layer 12. This reverses the script's old default direction, so that the recipient is the model with an SAE.
- SAE: `albertlieadrian/qwen2.5-0.5b-sae-101`, `blocks.11.hook_resid_post`, 16,384 features. Layer 12 in this repo is the output of block 11, so the two match.
- The state is taken at the last token of the subject, not the last token of the prompt.

```
1 x 960 => 1 x 896 => 1 x 16384
```

**Results so far**

- Recall on 826 facts: donor 28.6%, recipient 21.9%. Both were right on enough facts to give 133 training pairs, and the outlier filter kept all 133.
- France → Germany swap (capital): the mapped donor state gives the same answer as the recipient's own state.

| Patch | "The capital of Germany is" |
|---|---|
| No swap | Berlin |
| Recipient's own France state | Paris |
| Donor's France state, mapped | Paris |

- Cosine between the mapped state and the recipient's own state: 0.778.
- Both states go through the SAE. This is one example; the feature comparison has no saved output yet.

**Built to answer the question**

- Notebook cells that plot the top features for the own and mapped states side by side, and label each by how often it fires and on which subjects.
- `feature_survival.py`: do rare features survive the mapping less than generic ones? Uses held-out subjects, with same-size random noise as a control and a different subject's mapped state as a floor.
- `answer_split.py`: when the mapped state gives the same answer as the recipient's own state, did the same features fire? Uses up to 600 held-out subjects, split by whether the answers agree and compared within each relation.

**Fix**

- `svd_checked` in `maps.py` now retries with SciPy when torch's SVD fails its checks. On macOS, torch's CPU SVD can return wrong factors for rank-deficient matrices.

**Next**

- Save the output of `feature_survival.py` and `answer_split.py`, and record the numbers here.
- The key was fitted on only 133 pairs for a 960 → 896 map. Check whether more facts improve it.

## 2026-12-29: Defining the test

**Test**

1. Take the donor model's residual stream activations at the last token.
2. Map them into the recipient model's space.
3. Pass the result through the recipient model's own SAE.

```
1 x d_don_model => 1 x d_rec_model => 1 x d_rec_sae
```

**Question**

There may be a subset of rotations between the donor and recipient models where rotating the donor's last token onto the recipient gives the same answer the recipient gave. When that happens, did the same features fire, using the recipient's SAE to decode?

**Working out the shapes**

`sae_encode` on one row of data:

```
n x d_model => n x d_sae
```

At every token position from 0 to n-1, based on the activations in the residual stream at some layer, these are the features that were activated.

Plato's Key is trained on:

```
training_n x d_don_model, training_n x d_rec_model
```

For each training example, these are the activations at some layer of the residual stream, at the position of the subject of the prompt.

Applying it:

```
pk.transform(training_n x d_don_model) => training_n x d_rec_model
```

It could also be a single row:

```
pk.transform(1 x d_don_model) => 1 x d_rec_model
```

## 2026-12-21: Starting idea

**Read:** [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), which says one model's internal states can be rotated into another's.

**Extension:** If the models' spaces are geometrically mappable, then SAEs and linear probes trained on one base model should transfer to other base models with some kind of transformation.
