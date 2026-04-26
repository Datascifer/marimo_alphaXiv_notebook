# Exclusive Self Attention (XSA)

**An interactive marimo notebook for understanding when attention should look outward.**

Transformers use self-attention to gather context. But recent work on **Exclusive Self Attention (XSA)** highlights a surprising behavior: attention outputs can remain strongly aligned with the token's own value vector.

In plain English:

> Attention is supposed to gather context, but it can partially copy itself.

This notebook visualizes that behavior, implements XSA in PyTorch, and tests a small extension called **Soft XSA**.

---

## Core Idea

Standard attention produces an output vector `y_i`. XSA removes the component of `y_i` aligned with the token's own value vector `v_i`:

```text
z_i = y_i - ((y_i^T v_i) / ||v_i||^2) v_i
```

Soft XSA adds a continuous exclusion strength `lambda`:

```text
z_i = y_i - lambda * ((y_i^T v_i) / ||v_i||^2) v_i
```

where:

* `lambda = 0` gives standard attention
* `lambda = 1` gives full XSA
* intermediate values let us study partial self-exclusion

---

## Visual Intuition

```mermaid
flowchart LR
    X[Token representation x_i] --> QKV[Project to q_i, k_i, v_i]
    QKV --> SA[Standard self-attention]
    SA --> Y[Attention output y_i]
    QKV --> V[Self value vector v_i]
    Y --> P[Remove projection onto v_i]
    V --> P
    P --> Z[XSA output z_i]

    Y -. can remain self-aligned .-> V
    Z -. forced away from self-direction .-> V
```

Standard attention can mix two jobs:

1. reusing the current token's own information
2. gathering information from context

XSA makes the division sharper by forcing the attention output away from the token's own value direction.

---

## What's in the Notebook

The notebook is structured as a set of **mechanistic probes**: small, controlled experiments designed to isolate attention behavior.

### 1. Geometry Demo

A 2D projection-removal visualization showing exactly what XSA subtracts.

### 2. Attention Microscope

An interactive attention block that measures:

```text
cos(y_i, v_i)
```

before and after applying XSA.

### 3. Repeating-Pattern Probe

A lightweight synthetic sequence task that tracks both:

* task performance, measured by loss
* internal behavior, measured by self-similarity

### 4. Context-Demand Sweep

The main figure of the notebook.

The task is made progressively more context-dependent by increasing how far back the target token depends on the input.

**Core insight:**

> XSA is most useful when the model needs to retrieve information from context rather than rely on the current token.

### 5. Soft XSA Extension

Soft XSA turns XSA from a binary choice into a continuum. Instead of asking whether to remove self-information completely, we can ask:

> How much self-information should attention be allowed to keep?

---

## Why This Matters

XSA changes the role of attention:

| Standard Attention                          | XSA                                            |
| ------------------------------------------- | ---------------------------------------------- |
| Mixes self-processing and context gathering | Pushes attention toward context gathering      |
| Can reuse token information                 | Removes self-copying by construction           |
| Blurs responsibilities with the FFN         | Separates attention and FFN roles more cleanly |

This is especially relevant when useful information lives elsewhere in the sequence.

Potential use cases include:

* **Code understanding**: variables and functions often depend on definitions many lines earlier
* **Legal and structured documents**: clauses refer back to earlier definitions and obligations
* **Retrieval-augmented generation**: answers should use retrieved context, not over-focus on the prompt token
* **Long conversations**: later responses depend on earlier facts and commitments

---

## Running the Notebook

### Requirements

* Python 3.10+
* marimo
* PyTorch
* matplotlib

### Install

```bash
pip install marimo torch matplotlib
```

### Run

```bash
marimo run xsa_marimo_notebook_final.py
```

Then open the app in your browser.

---

## Design Philosophy

This project prioritizes:

* **clarity over scale**: small experiments with visible behavior
* **interactivity**: sliders and plots that respond immediately
* **mechanistic understanding**: inspecting why the method works, not only whether loss improves

This is not a benchmark reproduction. It is a controlled environment for understanding attention.

---

## Main Takeaway

> Standard attention can partially reuse the current token.
> XSA removes that option, forcing attention to rely more on context.

---

## Links

* Notebook: [https://molab.marimo.io/your-notebook](https://molab.marimo.io/your-notebook)
* Competition: [https://lnkd.in/gMsACwp3](https://lnkd.in/gMsACwp3)

---

## Acknowledgements

Built for the **alphaXiv x marimo notebook competition**.

Inspired by recent work on attention similarity bias and Exclusive Self Attention: [https://www.alphaxiv.org/abs/2603.09078](https://www.alphaxiv.org/abs/2603.09078).
