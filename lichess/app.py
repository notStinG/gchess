"""
Which chess opening should you play for your time control?  (Lichess, January 2026)
==================================================================================
Streamlit dashboard for the capstone. Reads lichess_out/lichess.duckdb, which the
notebook (lichess_fixed.ipynb) creates. Close the notebook before starting the app,
otherwise the database file may be locked.

Run (from any folder):
    pip install "streamlit>=1.50" plotly duckdb pandas pyarrow
    python -m streamlit run app.py

Tabs:
    1. Data                  - where the numbers come from (short), games per cell
    2. Cheat sheet           - best opening per time control x rating band, + find yours
    3. Compare time controls - pick any two time controls and a rating band
"""
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DB_PATH = Path(__file__).parent / "lichess_out" / "lichess.duckdb"

MAIN_TCS = ["bullet", "blitz", "rapid"]                    # enough games to rank openings
ALL_TCS = ["bullet", "blitz", "rapid", "classical"]
BAND_ORDER = ["beginner (<1000)", "novice (1000-1499)",
              "intermediate (1500-1999)", "high (2000+)"]
# Openings chosen by Black that don't have "Defense" in the name (same list as the notebook)
BLACK_EXTRA = [
    "Englund Gambit", "Benko Gambit", "Old Benoni", "Latvian Gambit",
    "Elephant Gambit", "Russian Game", "Benoni", "Modern Benoni",
    "Queen's Gambit Refused", "Rousseau Gambit", "Hippopotamus",
]

# Colours: one meaning each, used the same way on every chart
BLUE, RED, ORANGE, GREY = "#257de0", "#ec4647", "#f47230", "#9a9a9a"
LIGHT_BLUE, LIGHT_GREY = "#dbe9fb", "#f2f2f2"
DIVERGING = [[0, RED], [0.5, "#f5f5f5"], [1, BLUE]]          # red = worse, blue = better

st.set_page_config(page_title="Which opening should you play?", page_icon="♞", layout="wide")


# ================================================================== data
BAND_SQL = """CASE WHEN {x} < 1000 THEN 'beginner (<1000)'
                   WHEN {x} < 1500 THEN 'novice (1000-1499)'
                   WHEN {x} < 2000 THEN 'intermediate (1500-1999)'
                   ELSE 'high (2000+)' END"""


@st.cache_resource
def get_con():
    """In-memory DuckDB with the notebook's database attached read-only."""
    con = duckdb.connect()
    con.execute(f"ATTACH '{DB_PATH.as_posix()}' AS src (READ_ONLY)")
    cols = set(con.execute("SELECT * FROM src.games LIMIT 0").df().columns)

    # work out any column the notebook didn't save
    fallback = {
        "white_score": "CASE result WHEN '1-0' THEN 1.0 WHEN '0-1' THEN 0.0 ELSE 0.5 END",
        "expected_white": "1 / (1 + pow(10, -(white_elo - black_elo) / 400))",
        "opening_family": "trim(split_part(opening, ':', 1))",
        "termination": "NULL::VARCHAR",
    }
    extra = "".join(f", {sql} AS {name}" for name, sql in fallback.items() if name not in cols)
    con.execute(f"CREATE OR REPLACE VIEW games AS SELECT *{extra} FROM src.games")

    # one row per game, counted for the side that CHOSE the opening,
    # edge = score over Elo expectation minus the average for that colour & time control
    black_extra = ", ".join("'" + o.replace("'", "''") + "'" for o in BLACK_EXTRA)
    elo = "(CASE WHEN chooser = 'white' THEN white_elo ELSE black_elo END)"
    con.execute(f"""
    CREATE OR REPLACE VIEW player_games AS
    WITH base AS (
        SELECT *, regexp_replace(opening_family, ' (Accepted|Declined)$', '') AS opening_base
        FROM games WHERE time_class IN ('bullet', 'blitz', 'rapid', 'classical')
    ), tagged AS (
        SELECT *, CASE WHEN regexp_matches(opening_base, 'Defen[cs]e')
                            OR opening_base IN ({black_extra})
                       THEN 'black' ELSE 'white' END AS chooser
        FROM base
    ), scored AS (
        SELECT time_class,
               CASE WHEN chooser = 'white' THEN 'White' ELSE 'Black' END AS side,
               {BAND_SQL.format(x=elo)} AS player_band,
               opening_base AS opening,
               CASE WHEN chooser = 'white' THEN white_score - expected_white
                    ELSE expected_white - white_score END AS soe
        FROM tagged
    )
    SELECT *, soe - avg(soe) OVER (PARTITION BY time_class, side) AS edge
    FROM scored""")
    return con


@st.cache_data
def q(sql, **params):
    return get_con().execute(sql, params or None).df()


def opening_table(group_by, where="TRUE", min_n=300, **params):
    """Edge per opening, with 95% range, in points per 100 games."""
    return q(f"""
        SELECT {group_by}, side, opening, count(*) AS games,
               100 * avg(edge) AS edge,
               100 * (avg(edge) - 1.96 * stddev_samp(edge) / sqrt(count(*))) AS low95,
               100 * (avg(edge) + 1.96 * stddev_samp(edge) / sqrt(count(*))) AS high95
        FROM player_games WHERE {where}
        GROUP BY {group_by}, side, opening
        HAVING count(*) >= {int(min_n)}""", **params)


def best_per(df, keys):
    """Keep the top opening (by the low end of its 95% range) in each group."""
    return df.sort_values("low95", ascending=False).groupby(keys).head(1)


def label(r):
    return f"{r.opening} ({r.side[0]})"


def clean_axes(fig, height=420):
    fig.update_layout(template="simple_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(size=13), title_font=dict(size=16), legend_title_text="")
    fig.update_xaxes(showgrid=True, gridcolor="#eeeeee")
    return fig


if not DB_PATH.exists():
    st.error(f"Can't find {DB_PATH}. Open lichess_fixed.ipynb, press Run All, close the "
             "notebook, then start this app again.")
    st.stop()

totals = q("""SELECT count(*) AS games, count(DISTINCT opening_family) AS openings FROM games
              WHERE time_class IN ('bullet', 'blitz', 'rapid', 'classical')""").iloc[0]

# all ratings, bullet/blitz/rapid, 1,000+ games per cell: used for the "safe picks" line
wide = (opening_table("time_class", "time_class IN ('bullet', 'blitz', 'rapid')", min_n=1000)
        .pivot_table(index=["side", "opening"], columns="time_class", values="edge")
        .reindex(columns=MAIN_TCS).dropna().reset_index())


# ================================================================== header
st.title("♞ Which chess opening should you play?")
st.caption(f"{totals.games:,} rated Lichess games · January 2026 · {totals.openings} openings")

tab1, tab2, tab3 = st.tabs(["① Data", "② Cheat sheet", "③ Compare time controls"])

# ================================================================== 1. DATA
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Games", f"{totals.games:,}")
    c2.metric("Openings", f"{totals.openings}")
    c3.metric("Time controls", "4")

    grid = q("""SELECT time_class, player_band, count(*) AS games FROM player_games GROUP BY ALL""")
    grid = (grid.pivot(index="time_class", columns="player_band", values="games")
                .reindex(index=ALL_TCS, columns=BAND_ORDER))
    fig = px.imshow(grid, text_auto=",", aspect="auto", color_continuous_scale="Blues",
                    labels=dict(x="", y="", color="Games"))
    fig.update_layout(title="Games per time control and rating band (small cells = less reliable)")
    fig.update_coloraxes(showscale=False)
    st.plotly_chart(clean_axes(fig, 320), width="stretch")

    with st.expander("Method and limits"):
        st.markdown("""
- **Who plays an opening:** the side that chose it. Black for *Defenses*, White for the rest.
- **Edge:** result minus what the rating gap predicts, compared with the average opening
  for the same colour and time control. **+1.0 = one extra point per 100 games.**
- **Ranking:** by the low end of the 95% range, so small lucky samples can't win.
- **Limits:** one month of games; classical is too small to rank; correlation, not causation.
""")

# ================================================================== 2. CHEAT SHEET
with tab2:
    st.subheader("Cheat sheet")
    side_sheet = st.segmented_control("Colour", ["White", "Black"], default="White",
                                      key="sheet_side") or "White"

    # best opening per time control x rating band (300+ games), plus an "All ratings" row (1,000+)
    by_band = best_per(opening_table("time_class, player_band",
                                     "time_class IN ('bullet', 'blitz', 'rapid') AND side = $side",
                                     min_n=300, side=side_sheet), ["time_class", "player_band"])
    overall = best_per(opening_table("time_class",
                                     "time_class IN ('bullet', 'blitz', 'rapid') AND side = $side",
                                     min_n=1000, side=side_sheet), ["time_class"])
    overall["player_band"] = "All ratings"
    cells = pd.concat([overall, by_band])
    cells["text"] = cells.opening + "  " + cells.edge.map("{:+.1f}".format)
    rows = ["All ratings"] + BAND_ORDER

    text = (cells.pivot(index="player_band", columns="time_class", values="text")
                 .reindex(index=rows, columns=MAIN_TCS).fillna("—"))
    low = (cells.pivot(index="player_band", columns="time_class", values="low95")
                .reindex(index=rows, columns=MAIN_TCS))
    text.columns = [c.capitalize() for c in text.columns]
    low.columns = text.columns
    text.index.name = "Rating"

    # blue cell = edge clearly above zero; grey = could be luck
    def cell_style(v):
        if pd.isna(v):
            return ""
        return (f"background-color: {LIGHT_BLUE}; color: #191919" if v > 0
                else f"background-color: {LIGHT_GREY}; color: #777777")
    colour = low.apply(lambda col: col.map(cell_style))
    styled = text.style.apply(lambda _: colour, axis=None)

    left, right = st.columns([3, 1])
    left.dataframe(styled, width="stretch")
    with right:
        st.markdown(f"""
**How to read it**

**+3.2** = 3.2 extra points per 100 games compared with the average {side_sheet} opening.

🟦 **Blue**: clear edge, worth learning.
⬜ **Grey**: top of the list, but could be luck.
**—** not enough games.
""")

    safe = wide[(wide[MAIN_TCS] > 0).all(axis=1)].sort_values("rapid", ascending=False)
    if not safe.empty:
        st.success("**Safe in every time control:** "
                   + ", ".join(label(r) for r in safe.itertuples()))

    # ---------------------------------------------------------- find your opening
    st.divider()
    st.subheader("🎯 Find the best opening for you")
    f1, f2, f3, f4 = st.columns([1, 1.4, 1, 1.2])
    tc_pick = f1.selectbox("Time control", ALL_TCS, index=1)
    band_pick = f2.selectbox("Your rating", BAND_ORDER, index=2)
    side_pick = f3.segmented_control("You play as", ["White", "Black"], default="White",
                                     key="find_side") or "White"
    min_n = f4.select_slider("Min games per opening", [100, 200, 300, 500, 1000], value=300,
                             help="Fewer games = more openings shown, but less reliable.")

    mine = (opening_table("time_class, player_band",
                          "time_class = $tc AND player_band = $band AND side = $side",
                          min_n=min_n, tc=tc_pick, band=band_pick, side=side_pick)
            .sort_values("low95", ascending=False).head(10).reset_index(drop=True))

    if mine.empty:
        st.info(f"No opening has {min_n}+ games here. Lower 'Min games'.")
    else:
        # podium: the top 3 as big cards
        medals = ["🥇", "🥈", "🥉"]
        for col, (i, r) in zip(st.columns(3), mine.head(3).iterrows()):
            with col.container(border=True):
                st.markdown(f"#### {medals[i]} {r.opening}")
                st.metric("Edge (pts per 100 games)", f"{r.edge:+.1f}",
                          delta="clear edge" if r.low95 > 0 else "could be luck",
                          delta_color="normal" if r.low95 > 0 else "off")
                st.caption(f"{r.games:,} games")

        # chart: top 3 big and blue with their values, the rest small and grey
        plot = mine.iloc[::-1]                                   # best at the top
        top3 = plot.index < 3
        fig = go.Figure(go.Scatter(
            x=plot.edge, y=plot.opening, mode="markers+text",
            marker=dict(size=[16 if t else 10 for t in top3],
                        color=[BLUE if t else GREY for t in top3]),
            text=[f"{v:+.1f}" if t else "" for v, t in zip(plot.edge, top3)],
            textposition="top center",
            error_x=dict(type="data", symmetric=False, array=plot.high95 - plot.edge,
                         arrayminus=plot.edge - plot.low95, color="#cccccc", thickness=2),
            customdata=plot[["games", "low95", "high95"]],
            hovertemplate="<b>%{y}</b><br>edge %{x:+.1f} pts<br>95%% range %{customdata[1]:+.1f} "
                          "to %{customdata[2]:+.1f}<br>%{customdata[0]:,} games<extra></extra>"))
        fig.add_vline(x=0, line_dash="dot", line_color=GREY)
        fig.update_layout(title=f"Top {len(plot)}: {tc_pick}, {band_pick}, {side_pick}",
                          xaxis_title="Edge vs. average opening (pts per 100 games)")
        st.plotly_chart(clean_axes(fig, 100 + 40 * len(plot)), width="stretch")
        st.caption("Dot = edge, line = 95% range. Right of the dotted line = better than average.")

# ================================================================== 3. COMPARE TIME CONTROLS
with tab3:
    st.subheader("Does the best opening change with the clock?")
    g1, g2, g3, g4 = st.columns(4)
    tc_a = g1.selectbox("Time control A", ALL_TCS, index=0)
    others = [t for t in ALL_TCS if t != tc_a]
    tc_b = g2.selectbox("Time control B", others,
                        index=others.index("rapid") if "rapid" in others else 0)
    band_cmp = g3.selectbox("Rating", ["All ratings"] + BAND_ORDER)
    side_cmp = g4.selectbox("Colour", ["Both", "White", "Black"])

    if band_cmp == "All ratings":
        per_tc = opening_table("time_class", min_n=1000)
        min_cmp = 1000
    else:
        per_tc = opening_table("time_class", "player_band = $band", min_n=300, band=band_cmp)
        min_cmp = 300
    if side_cmp != "Both":
        per_tc = per_tc[per_tc.side == side_cmp]
    cmp = (per_tc.pivot_table(index=["side", "opening"], columns="time_class", values="edge")
                 .reindex(columns=ALL_TCS).reset_index())
    pair = cmp.dropna(subset=[tc_a, tc_b]).copy()

    if pair.empty:
        st.info(f"Not enough openings with {min_cmp:,}+ games in both {tc_a} and {tc_b} "
                "for this group. Try another rating or time control.")
    else:
        pair["diff"] = pair[tc_a] - pair[tc_b]
        pair["label"] = pair.apply(label, axis=1)

        # biggest winners and losers
        movers = (pd.concat([pair.nsmallest(6, "diff"), pair.nlargest(6, "diff")])
                    .drop_duplicates("label").sort_values("diff"))
        movers["better in"] = movers["diff"].gt(0).map({True: tc_a, False: tc_b})
        fig = px.bar(movers, x="diff", y="label", orientation="h", color="better in",
                     color_discrete_map={tc_a: BLUE, tc_b: RED},
                     hover_data={"label": False, tc_a: ":+.1f", tc_b: ":+.1f",
                                 "diff": ":+.1f", "better in": False},
                     labels={"diff": f"Edge in {tc_a} minus edge in {tc_b} (pts per 100 games)",
                             "label": ""},
                     title=f"Biggest winners and losers: {tc_a} vs {tc_b}, {band_cmp}")
        fig.add_vline(x=0, line_color=GREY)
        st.plotly_chart(clean_axes(fig, 460), width="stretch")
        st.caption(f"Blue: better in {tc_a}. Red: better in {tc_b}. (W)/(B) = White's/Black's opening.")

        # ------------------------------------------------ every opening at once: heatmap
        # One line per opening turns into spaghetti, so each opening is one heatmap row
        # instead: colour = edge, read across a row to follow one opening.
        # Sorted by the A minus B difference, so the openings that change most sit at the ends.
        st.markdown("##### Every opening at a glance")
        tcs_here = [t for t in ALL_TCS if pair[t].notna().any()]
        heat = (pair.sort_values("diff", ascending=False).set_index("label")[tcs_here]
                    .round(1).rename(columns=str.capitalize))
        lim = max(1.0, float(heat.abs().max().max()))
        fig = px.imshow(heat, text_auto=True, aspect="auto", color_continuous_scale=DIVERGING,
                        zmin=-lim, zmax=lim, labels=dict(x="", y="", color="Edge"))
        fig.update_xaxes(side="top")
        st.plotly_chart(clean_axes(fig, 120 + 26 * len(heat)), width="stretch")
        st.caption(f"Blue = better than the average opening, red = worse. "
                   f"Top rows gain most in {tc_a}, bottom rows in {tc_b}. Blank = too few games.")

        # ------------------------------------------------ a few openings as lines (max 5)
        with st.expander("Compare up to 5 openings across all time controls"):
            options = sorted(cmp.dropna(subset=MAIN_TCS).apply(label, axis=1)) \
                if cmp[MAIN_TCS].notna().all(axis=1).any() else sorted(pair.label)
            default = [o for o in ["Scandinavian Defense (B)", "Caro-Kann Defense (B)",
                                   "Queen's Gambit (W)"] if o in options] or options[:3]
            pick = st.multiselect("Openings (max 5)", options, default=default, max_selections=5)
            if pick:
                sel = cmp[cmp.apply(label, axis=1).isin(pick)].copy()
                sel["label"] = sel.apply(label, axis=1)
                long = (sel.melt(id_vars="label", value_vars=ALL_TCS,
                                 var_name="time control", value_name="edge").dropna())
                fig = px.line(long, x="time control", y="edge", color="label", markers=True,
                              category_orders={"time control": ALL_TCS},
                              labels={"edge": "Edge (pts per 100 games)", "label": ""})
                fig.add_hline(y=0, line_dash="dot", line_color=GREY)
                st.plotly_chart(clean_axes(fig, 380), width="stretch")
