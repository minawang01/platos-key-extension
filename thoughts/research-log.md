# Research log: SAE transfer test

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
