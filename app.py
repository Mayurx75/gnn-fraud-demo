import numpy as np, networkx as nx, matplotlib.pyplot as plt, streamlit as st

st.set_page_config(page_title="Suspicious transaction explorer", layout="wide")

@st.cache_data
def load():
    d = np.load("demo_data.npz")
    return {k: d[k] for k in d.files}

d = load()
y, test, sage, rf, ei = d["y"], d["test_mask"], d["sage"], d["rf"], d["edge_index"]
NAME = {0: "licit", 1: "illicit", 2: "unknown"}
COLOR = {0: "tab:green", 1: "tab:red", 2: "lightgrey"}

@st.cache_resource
def adjacency():
    a = {}
    for s, t in ei.T:
        a.setdefault(int(s), set()).add(int(t))
        a.setdefault(int(t), set()).add(int(s))
    return a

def hood(n, hops=2, cap=60):
    A, seen, frontier = adjacency(), {n}, {n}
    for _ in range(hops):
        nxt = set().union(*(A.get(u, set()) for u in frontier)) - seen
        nxt = set(list(nxt)[: max(0, cap - len(seen))])
        seen |= nxt
        frontier = nxt
    return seen

st.title("Suspicious transaction explorer")
st.caption("Replays saved GraphSAGE and Random Forest predictions for the held-out "
           "test set (Elliptic Bitcoin data). It does not score new transactions.")

thr = st.sidebar.slider("Decision threshold", 0.05, 0.95, 0.5, 0.05)
view = st.sidebar.radio("Show", [
    "Flagged by GraphSAGE", "Illicit but missed", "False alarms", "Any test transaction"])
min_nodes = st.sidebar.slider("Minimum neighbourhood size", 1, 40, 1)

ids = np.flatnonzero(test)
flag = sage[ids] > thr
truth = y[ids]
pick = {
    "Flagged by GraphSAGE": flag,
    "Illicit but missed": (truth == 1) & ~flag,
    "False alarms": (truth == 0) & flag,
    "Any test transaction": np.ones_like(flag),
}[view]
ids = ids[pick]
ids = ids[np.argsort(-sage[ids])][:2000]
ids = np.array([i for i in ids if len(hood(int(i))) >= min_nodes][:500])

if len(ids) == 0:
    st.info("No transactions match these filters. Try a different threshold or a smaller neighbourhood size.")
    st.stop()

n = st.selectbox("Transaction", ids, format_func=lambda i: f"#{i}  (GraphSAGE score {sage[i]:.2f})")

c1, c2, c3 = st.columns(3)
c1.metric("GraphSAGE score", f"{sage[n]:.2f}")
c2.metric("Random Forest score", f"{rf[n]:.2f}")
c3.metric("True label", NAME[int(y[n])])

nodes = hood(int(n))
mask = np.isin(ei[0], list(nodes)) & np.isin(ei[1], list(nodes))
G = nx.DiGraph()
G.add_nodes_from(nodes)
G.add_edges_from(ei[:, mask].T.tolist())

fig, ax = plt.subplots(figsize=(6, 5))
nx.draw(G, nx.spring_layout(G, seed=1), ax=ax,
        node_color=[COLOR[int(y[v])] for v in G.nodes],
        node_size=[500 if v == n else 90 for v in G.nodes],
        edge_color="grey", arrowsize=7, with_labels=False)
ax.set_title("2-hop neighbourhood (red illicit, green licit, grey unknown)")
st.pyplot(fig)