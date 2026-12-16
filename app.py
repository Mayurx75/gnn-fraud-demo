import functools
import numpy as np, pandas as pd, networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import streamlit as st

st.set_page_config(page_title="Suspicious transaction explorer", page_icon="🕸️", layout="wide")

# ------------------------------------------------------------------ data
@st.cache_resource
def load():
    d = np.load("demo_data.npz")
    return {k: d[k] for k in d.files}

D = load()
y, test, sage, rf, ei = D["y"], D["test_mask"], D["sage"], D["rf"], D["edge_index"]
NAME = {0: "licit", 1: "illicit", 2: "unknown"}
COLOR = {0: "tab:green", 1: "tab:red", 2: "lightgrey"}
TEST_IDS = np.flatnonzero(test)
Y_T, SAGE_T, RF_T = y[TEST_IDS], sage[TEST_IDS], rf[TEST_IDS]

@st.cache_resource
def adjacency():
    a = {}
    for s, t in ei.T:
        a.setdefault(int(s), set()).add(int(t))
        a.setdefault(int(t), set()).add(int(s))
    return a

@functools.lru_cache(maxsize=None)
def hood_set(n, hops, cap=60):
    A, seen, frontier = adjacency(), {n}, {n}
    for _ in range(hops):
        nxt = set().union(*(A.get(u, set()) for u in frontier)) - seen
        nxt = set(sorted(nxt)[: max(0, cap - len(seen))])
        seen |= nxt
        frontier = nxt
    return frozenset(seen)

def confusion(truth, prob, thr):
    pred = prob > thr
    tp = int(np.sum(pred & (truth == 1))); fp = int(np.sum(pred & (truth == 0)))
    fn = int(np.sum(~pred & (truth == 1))); tn = int(np.sum(~pred & (truth == 0)))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=p, recall=r, f1=f)

@st.cache_data
def pr_curve(truth, prob):
    order = np.argsort(-prob)
    yt = truth[order]
    tp = np.cumsum(yt)
    prec = tp / np.arange(1, len(yt) + 1)
    rec = tp / max(1, yt.sum())
    ap = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
    return rec, prec, ap

# ------------------------------------------------------------------ sidebar
st.sidebar.header("Controls")
thr = st.sidebar.slider(
    "Decision threshold", 0.05, 0.95, 0.5, 0.05,
    help="A transaction counts as 'flagged' when a model's score is above this value.")
view = st.sidebar.radio(
    "Show transactions that are", [
        "Flagged by GraphSAGE", "Illicit but missed", "False alarms",
        "Where the two models disagree", "Any test transaction"],
    help="Filters the list in the Explorer tab. The list is always from the held-out test set.")
min_nodes = st.sidebar.slider(
    "Minimum neighbourhood size", 1, 40, 1,
    help="Hides transactions with very few neighbours so you can find ones with a visible cluster. Try 15.")
hops = st.sidebar.radio("Neighbourhood radius", [1, 2], index=1, horizontal=True,
                        format_func=lambda h: f"{h} hop" + ("s" if h > 1 else ""),
                        help="1 hop = direct neighbours only. 2 hops = neighbours of neighbours (capped at 60 nodes).")
st.sidebar.caption("Move the threshold and watch both the Explorer lists and the Model performance numbers change.")

# ------------------------------------------------------------------ header
st.title("🕸️ Suspicious transaction explorer")
st.markdown(
    "This app lets you **inspect individual Bitcoin transactions** and compare what two models said about them: "
    "a **GraphSAGE** graph neural network and a **Random Forest** baseline. It replays predictions saved from the "
    "training notebook on the **held-out later time steps** of the Elliptic dataset. It does **not** score new transactions.")
h1, h2, h3, h4 = st.columns(4)
h1.metric("Test transactions", f"{len(TEST_IDS):,}", help="Labelled transactions from the later time steps, never used in training.")
h2.metric("Truly illicit", f"{int(Y_T.sum()):,}", f"{100 * Y_T.mean():.1f}% of test", delta_color="off",
          help="Illicit transactions are rare, which is why accuracy would be a misleading metric here.")
h3.metric("Decision threshold", f"{thr:.2f}", help="Set in the sidebar.")
h4.metric("Graph size", f"{len(y):,} nodes", f"{ei.shape[1]:,} edges", delta_color="off",
          help="Includes training and unlabelled transactions too, because they still pass messages in the graph.")

tab_x, tab_p, tab_h, tab_a = st.tabs(["🔎 Explorer", "📊 Model performance", "📖 How to read this", "ℹ️ About"])

# ------------------------------------------------------------------ explorer
def candidates():
    flag_g = SAGE_T > thr
    flag_r = RF_T > thr
    pick = {
        "Flagged by GraphSAGE": flag_g,
        "Illicit but missed": (Y_T == 1) & ~flag_g,
        "False alarms": (Y_T == 0) & flag_g,
        "Where the two models disagree": flag_g != flag_r,
        "Any test transaction": np.ones_like(flag_g),
    }[view]
    ids = TEST_IDS[pick]
    key = -np.abs(sage[ids] - rf[ids]) if view.startswith("Where") else -sage[ids]
    ids = ids[np.argsort(key)][:2000]
    ids = [int(i) for i in ids if len(hood_set(int(i), 2)) >= min_nodes][:500]
    return ids

def verdict(truth, g, r):
    if truth == 1:
        if g and r: return "success", "**Both models caught this illicit transaction.** Both scores are above the threshold, so this is a true positive for each."
        if g: return "success", "**GraphSAGE caught it; the Random Forest missed it.** This is the kind of case where graph context may have helped, although one example is not proof."
        if r: return "warning", "**The Random Forest caught it; GraphSAGE missed it.** This is a false negative for GraphSAGE."
        return "error", "**Both models missed this illicit transaction.** Both scores are below the threshold, so it is a false negative for each. These are the cases that matter most in real fraud work."
    if not g and not r: return "success", "**Both models correctly left this licit transaction alone.** This is a true negative for each."
    if g and not r: return "warning", "**False alarm from GraphSAGE.** It flagged a legitimate transaction while the Random Forest did not. This is the precision problem."
    if r and not g: return "warning", "**False alarm from the Random Forest.** It flagged a legitimate transaction while GraphSAGE did not."
    return "error", "**Both models raised a false alarm** on this legitimate transaction."

def explorer():
    ids = candidates()
    st.subheader("1. Pick a transaction")
    st.markdown(f"Choose one of the transactions matching **{view.lower()}** at threshold **{thr:.2f}**. "
                "The list is sorted with the most confident (or most contested) cases first.")
    if not ids:
        st.info("No transactions match these filters. Lower the minimum neighbourhood size or change the threshold or the filter.")
        return
    c_sel, c_btn = st.columns([5, 1])
    with c_btn:
        st.write("")
        if st.button("🎲 Random", help="Jump to a random transaction from the current list."):
            st.session_state["pick"] = int(np.random.choice(ids))
    if st.session_state.get("pick") not in set(ids):
        st.session_state.pop("pick", None)
    with c_sel:
        n = st.selectbox("Transaction", ids, key="pick",
                         format_func=lambda i: f"#{i}   |   GraphSAGE {sage[i]:.2f}   |   Random Forest {rf[i]:.2f}   |   true: {NAME[int(y[i])]}")
    n = int(n)
    truth, g, r = int(y[n]), bool(sage[n] > thr), bool(rf[n] > thr)

    st.subheader("2. What the models said")
    a, b, c = st.columns(3)
    a.metric("GraphSAGE score", f"{sage[n]:.2f}", "flagged" if g else "not flagged", delta_color="inverse" if g else "off")
    b.metric("Random Forest score", f"{rf[n]:.2f}", "flagged" if r else "not flagged", delta_color="inverse" if r else "off")
    c.metric("True label", NAME[truth], help="From the Elliptic dataset's own labels.")
    kind, text = verdict(truth, g, r)
    getattr(st, kind)(text)
    with st.expander("What do these numbers mean?"):
        st.markdown(
            f"- **Score ({sage[n]:.2f} and {rf[n]:.2f}).** Each model's estimated probability that this transaction is illicit, from 0 to 1. "
            "GraphSAGE bases it on the transaction's own features **and** its neighbours' features. The Random Forest uses only the transaction's own features.\n"
            f"- **Flagged / not flagged.** A model flags a transaction when its score is above the threshold ({thr:.2f}). Raising the threshold flags fewer transactions: fewer false alarms, but more misses.\n"
            "- **True label.** The dataset's own label. This is the answer key the models are judged against. It is not something either model produced.\n"
            "- **Scores near the threshold are weak evidence.** A score of 0.52 and a score of 0.98 are both 'flagged' at 0.5, but they are very different levels of confidence.\n"
            "- **Models can be confidently wrong.** A score of 1.00 on a licit transaction is a confident false alarm, which is why the true label matters.")

    st.subheader("3. The transaction's neighbourhood")
    nodes = set(hood_set(n, hops))
    others = np.array(sorted(nodes - {n}), dtype=int)
    cnt = {k: int(np.sum(y[others] == k)) for k in (0, 1, 2)} if len(others) else {0: 0, 1: 0, 2: 0}
    indeg, outdeg = int(np.sum(ei[1] == n)), int(np.sum(ei[0] == n))
    f1c, f2c, f3c, f4c = st.columns(4)
    f1c.metric("Nodes shown", len(nodes), help=f"This transaction plus its neighbours within {hops} hop(s), capped at 60.")
    f2c.metric("Links in / out", f"{indeg} / {outdeg}", help="Edges arriving at and leaving from this transaction, as stored in the dataset.")
    f3c.metric("Neighbours labelled illicit", cnt[1])
    f4c.metric("Neighbours unlabelled", cnt[2], help="Most Elliptic transactions have no label.")

    mask = np.isin(ei[0], list(nodes)) & np.isin(ei[1], list(nodes))
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_edges_from(ei[:, mask].T.tolist())
    fig, ax = plt.subplots(figsize=(7, 5.2))
    nx.draw(G, nx.spring_layout(G, seed=1), ax=ax,
            node_color=[COLOR[int(y[v])] for v in G.nodes],
            node_size=[650 if v == n else 90 for v in G.nodes],
            edgecolors=["black" if v == n else "none" for v in G.nodes],
            edge_color="grey", arrowsize=7, with_labels=False)
    ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR[k], markersize=10, label=NAME[k]) for k in (1, 0, 2)],
              loc="upper right", frameon=False, title="Node label")
    ax.set_title(f"Transaction #{n} (large node) and its {hops}-hop neighbourhood")
    st.pyplot(fig)
    plt.close(fig)
    with st.expander("How do I read this graph?"):
        st.markdown(
            "- **Each dot is a transaction** and each arrow is a flow of coins from one transaction to another, as recorded in the dataset.\n"
            "- **The large outlined dot** is the transaction you selected. The others are its neighbours.\n"
            "- **Colours are true labels:** red is illicit, green is licit, grey is unlabelled. Most grey is normal because about 77% of Elliptic is unlabelled.\n"
            "- **Position carries no meaning.** The layout only spreads nodes out so they are readable.\n"
            "- **Many arrows into one node** (fan-in) is a consolidation pattern. Illicit activity can look like this, and so can a legitimate exchange, so it is a hint, not proof.\n"
            "- **No red neighbours** means the model was not simply flagging 'guilt by association'. It used the node's own features and its overall connectivity.\n"
            "- **A tiny graph** means the transaction has few connections, so there was little graph context for GraphSAGE to use. Raise the minimum neighbourhood size to avoid these.")

# ------------------------------------------------------------------ performance
def performance():
    st.subheader("How well do the models do at this threshold?")
    st.markdown(f"All numbers are for the **illicit class** on the **{len(TEST_IDS):,} test transactions**, at threshold **{thr:.2f}**. Move the slider and they update.")
    cg, cr = confusion(Y_T, SAGE_T, thr), confusion(Y_T, RF_T, thr)
    rec_g, prec_g, ap_g = pr_curve(Y_T, SAGE_T)
    rec_r, prec_r, ap_r = pr_curve(Y_T, RF_T)
    rows = []
    for name, cm, ap in (("GraphSAGE (seed 42)", cg, ap_g), ("Random Forest", cr, ap_r)):
        rows.append({"Model": name, "Precision": round(cm["precision"], 3), "Recall": round(cm["recall"], 3),
                     "F1": round(cm["f1"], 3), "PR-AUC (any threshold)": round(ap, 3)})
    st.dataframe(pd.DataFrame(rows).set_index("Model"), width="stretch")
    st.markdown("**Confusion counts** (how many transactions landed in each outcome):")
    cm_df = pd.DataFrame({
        "True positives (illicit, caught)": [cg["tp"], cr["tp"]],
        "False negatives (illicit, missed)": [cg["fn"], cr["fn"]],
        "False positives (licit, flagged)": [cg["fp"], cr["fp"]],
        "True negatives (licit, left alone)": [cg["tn"], cr["tn"]],
    }, index=["GraphSAGE (seed 42)", "Random Forest"])
    st.dataframe(cm_df, width="stretch")

    st.markdown("**Precision-recall curve.** Each curve shows the trade-off across all thresholds. The dot marks the current threshold.")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(rec_r, prec_r, label=f"Random Forest (PR-AUC {ap_r:.3f})", color="#14213d")
    ax.plot(rec_g, prec_g, label=f"GraphSAGE (PR-AUC {ap_g:.3f})", color="#c81d35")
    ax.scatter([cr["recall"]], [cr["precision"]], color="#14213d", zorder=5, s=60)
    ax.scatter([cg["recall"]], [cg["precision"]], color="#c81d35", zorder=5, s=60)
    ax.axhline(Y_T.mean(), color="grey", ls="--", lw=1, label=f"Random guess ({Y_T.mean():.3f})")
    ax.set_xlabel("Recall (share of illicit transactions caught)")
    ax.set_ylabel("Precision (share of flags that were right)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(loc="lower left"); ax.grid(alpha=.25)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("What does each of these mean?", expanded=True):
        st.markdown(
            "- **Precision:** of everything the model flagged, the share that really was illicit. Low precision means many false alarms and wasted investigator time.\n"
            "- **Recall:** of all the truly illicit transactions, the share the model caught. Low recall means fraud slips through.\n"
            "- **F1:** a single number that balances precision and recall. It is low if either one is low.\n"
            "- **PR-AUC:** the area under the precision-recall curve. It does not depend on the threshold, so it is the fairest single number for comparing models on rare-event data. Higher is better.\n"
            f"- **Random-guess line ({Y_T.mean():.3f}):** the PR-AUC a model would get by guessing. Anything well above it is learning real signal.\n"
            "- **Confusion counts:** true positives and true negatives are correct calls. False negatives are missed illicit transactions. False positives are false alarms.\n"
            "- **Why not accuracy?** About 93% of test transactions are licit, so a model that flags nothing would be 93% accurate and completely useless.")
    with st.expander("What should I take from this?"):
        winner = "Random Forest" if ap_r >= ap_g else "GraphSAGE"
        st.markdown(
            f"- On this saved run, **{winner}** has the higher PR-AUC ({max(ap_r, ap_g):.3f} vs {min(ap_r, ap_g):.3f}).\n"
            "- Random Forest tends to have much **higher precision**, and GraphSAGE raises more false alarms. This matches the published pattern on Elliptic, where tree models are a strong baseline.\n"
            "- Raising the threshold moves each dot up and left: more precision, less recall. No threshold is 'correct'. It depends on whether missed fraud or false alarms costs more.\n"
            "- **Caution:** this shows one GraphSAGE run (seed 42). The project website reports the 5-seed mean, which is lower, because seed 42 was a favourable run.")

# ------------------------------------------------------------------ help + about
def how_to_read():
    st.subheader("A plain-language guide")
    st.markdown("""
**The problem.** Money laundering rarely shows up in one transaction. It shows up in *patterns of connections*. This project tests whether looking at the network helps detect illicit Bitcoin transactions.

**The two models**
- **Random Forest** looks at each transaction by itself, using its own features.
- **GraphSAGE** is a graph neural network. Each transaction collects information from its neighbours before the model decides, so a transaction is judged partly by the company it keeps.

**The workflow in this app**
1. Choose a filter in the sidebar (for example *Illicit but missed*).
2. In **Explorer**, pick a transaction and read the verdict.
3. Look at the neighbourhood graph to see what the model had to work with.
4. In **Model performance**, see how the same threshold affects all test transactions.

**Three examples worth looking at**
- A **caught** illicit transaction, to see what a success looks like.
- An **illicit but missed** one, to see what the model fails to notice.
- A **false alarm**, to see what a wasted investigation looks like.

**The threshold in one sentence.** It is the dial between catching more fraud and raising fewer false alarms. Turning it one way costs you the other.
""")

def about():
    st.subheader("About this project")
    st.markdown(f"""
**Title:** Graph Neural Network Based Detection of Suspicious Financial Transactions

**Data:** the Elliptic Bitcoin dataset. {len(y):,} transactions (nodes), {ei.shape[1]:,} payment flows (edges), 165 anonymised features per node. Only about 23% of nodes are labelled illicit or licit; the rest are unknown but still take part in the graph.

**Split:** by time. Earlier time steps are used for training and later ones for testing, so the model never sees the future.

**Models:** a 2-layer GraphSAGE (128 hidden units, class-weighted loss, 200 epochs) and a Random Forest (200 trees, balanced class weights).

**What this app is:** a viewer of saved predictions from one trained GraphSAGE model (seed 42) and one Random Forest.

**Limitations**
- It cannot score new transactions. It only replays saved test-set results.
- One GraphSAGE seed is shown. Results vary between seeds.
- Bitcoin data, not bank data. The approach would transfer, but the numbers would not.
- No hyperparameter tuning and no validation set.
- Features are anonymised, so flagged transactions cannot be explained in domain terms.
""")

with tab_x: explorer()
with tab_p: performance()
with tab_h: how_to_read()
with tab_a: about()
