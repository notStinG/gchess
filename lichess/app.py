"""
Lichess openings x time control: findings brief (Streamlit + Plotly)
===================================================================
Reads lichess_out/lichess.duckdb made by the notebook. Close the notebook (or run
con.close() in it) before starting the app, or the database file may be locked.


Run:
    pip install "streamlit>=1.50" plotly duckdb pandas pyarrow
    streamlit run app.py


"""
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

DB_PATH = Path(__file__).parent / "lichess_out" / "lichess.duckdb" 
TIME_CLASS_ORDER = ["ultrabullet", "bullet", "blitz", "rapid", "classical"]
BAND_ORDER = ["beginner (<1000)", "novice (1000-1499)",
              "intermediate (1500-1999)", "high (2000+)"]

# Fixed colours: the same thing always gets the same colour on every chart.
SIDE_COLORS = {"white": "#257de0", "black": "#f47230"}
TC_COLORS = {"bullet": "#257de0", "blitz": "#f47230", "rapid": "#00b894", "classical": "#f2a600"}

st.set_page_config(page_title="Which opening should you learn?", layout="wide")


# ------------------------------------------------------------------ data helpers
# The app only needs your `games` TABLE. It builds its own `games`, `player_games`
# and `opening_stats` views on top of it, so it works whichever columns your
# notebook kept. Any column that's missing (e.g. white_score, elo_band) is
# worked out from the basic ones (result, white_elo, black_elo, opening).
# Openings chosen by Black that don't have "Defense" in the name (same list as the notebook)
BLACK_EXTRA = ["Englund Gambit", "Benko Gambit", "Old Benoni", "Latvian Gambit", "Elephant Gambit"]

BAND_SQL = """CASE WHEN {x} < 1000 THEN 'beginner (<1000)'
                   WHEN {x} < 1500 THEN 'novice (1000-1499)'
                   WHEN {x} < 2000 THEN 'intermediate (1500-1999)'
                   ELSE 'high (2000+)' END"""


def build_views(con):
    """Create the three views in memory (your .duckdb file is only read, never changed)."""
    cols = set(con.execute("SELECT * FROM src.games LIMIT 0").df().columns)

    # column -> SQL that computes it, used only when the column is missing
    fallback = {
        "white_score": "CASE result WHEN '1-0' THEN 1.0 WHEN '0-1' THEN 0.0 ELSE 0.5 END",
        "expected_white": "1 / (1 + pow(10, -(white_elo - black_elo) / 400))",
        "elo_band": BAND_SQL.format(x="(white_elo + black_elo) / 2"),
        "white_band": BAND_SQL.format(x="white_elo"),
        "black_band": BAND_SQL.format(x="black_elo"),
        "opening_family": "trim(split_part(opening, ':', 1))",
        "termination": "NULL::VARCHAR",
        "has_eval": "eval_after_10 IS NOT NULL" if "eval_after_10" in cols else "FALSE",
    }
    extra = ", ".join(f"{sql} AS {name}" for name, sql in fallback.items() if name not in cols)
    con.execute(f"CREATE OR REPLACE VIEW games AS SELECT *{', ' + extra if extra else ''} FROM src.games")

    has_evals = {"eval_after_5", "eval_after_10", "eval_after_15",
                 "blunders_white", "blunders_black"} <= cols
    if has_evals:
        own = "CASE WHEN chooser = 'white' THEN blunders_white ELSE blunders_black END"
        opp = "CASE WHEN chooser = 'white' THEN blunders_black ELSE blunders_white END"
    else:
        own = opp = "NULL::DOUBLE"

    # One row per game, counted for the side that CHOSE the opening (same as the notebook):
    # Black for "...Defense" openings (+ a few gambits), White for the rest.
    # "Gambit Accepted/Declined" is merged into the main gambit (the opponent picks that part).
    black_extra = ", ".join("'" + o.replace("'", "''") + "'" for o in BLACK_EXTRA)
    con.execute(f"""
    CREATE OR REPLACE VIEW player_games AS
    WITH base AS (
        SELECT *, regexp_replace(opening_family, ' (Accepted|Declined)$', '') AS opening_base
        FROM games
    ), tagged AS (
        SELECT *,
               CASE WHEN regexp_matches(opening_base, 'Defen[cs]e')
                            OR opening_base IN ({black_extra})
                       THEN 'black' ELSE 'white' END AS chooser
        FROM base
    ), scored AS (
        SELECT time_class, chooser AS side,
               CASE WHEN chooser = 'white' THEN white_band ELSE black_band END AS player_band,
               opening_base AS opening_family, termination,
               CASE WHEN chooser = 'white' THEN white_score ELSE 1 - white_score END AS score,
               CASE WHEN chooser = 'white' THEN white_score - expected_white
                    ELSE expected_white - white_score END AS score_over_exp,
               {own} AS own_blunders, {opp} AS opp_blunders
        FROM tagged
    )
    -- edge = score over expectation minus the average for that colour & time control
    -- (takes out White's first-move advantage so White and Black openings compare fairly)
    SELECT *, score_over_exp - avg(score_over_exp) OVER (PARTITION BY time_class, side) AS edge
    FROM scored""")

    con.execute("""
    CREATE OR REPLACE VIEW opening_stats AS
    SELECT time_class, player_band, side, opening_family,
           count(*)                           AS n,
           avg(score)                         AS score,
           avg(edge)                          AS edge,
           stddev_samp(edge) / sqrt(count(*)) AS se,
           avg((score = 0.5)::INT)            AS draw_rate
    FROM player_games GROUP BY ALL""")
    return cols, has_evals


@st.cache_resource
def get_con():
    """In-memory DuckDB with your file attached read-only as `src`."""
    con = duckdb.connect()
    con.execute(f"ATTACH '{DB_PATH.as_posix()}' AS src (READ_ONLY)")
    return con


@st.cache_data
def q(sql, **params):
    """Same helper as in the notebook: run SQL, get a DataFrame back."""
    return get_con().execute(sql, params or None).df()


if not DB_PATH.exists():
    st.error(f"Can't find {DB_PATH}. Run the notebook first (it saves it), "
             "then start this app from the same folder.")
    st.stop()

src_cols = set(get_con().execute("SELECT * FROM src.games LIMIT 0").df().columns)
need = {"time_class", "white_elo", "black_elo"}
missing = need - src_cols
if missing or not ({"opening", "opening_family"} & src_cols) or \
        not ({"result", "white_score"} & src_cols):
    st.error(f"Your games table is missing columns the app needs: {sorted(missing) or ''} "
             "plus one of opening/opening_family and one of result/white_score. "
             f"It has: {sorted(src_cols)}")
    st.stop()

cols, HAS_EVALS = build_views(get_con())
HAS_EVALS = HAS_EVALS and q("SELECT count(eval_after_10) AS k FROM games")["k"][0] > 0


def in_order(values, order):
    """Known labels in the order given, then anything else alphabetically."""
    values = [v for v in values if v is not None]
    return [v for v in order if v in values] + sorted(v for v in values if v not in order)

# ------------------------------------------------------------------ sidebar filters
st.sidebar.header("Filters")
min_n = st.sidebar.slider("Min games per opening (MIN_N)", 50, 2000, 300, step=50,
                          help="An opening needs at least this many games in a cell to be ranked.")
time_classes = in_order(q("SELECT DISTINCT time_class FROM games")["time_class"].tolist(),
                        TIME_CLASS_ORDER)
tc_pick = st.sidebar.selectbox("Time control", time_classes,
                               index=time_classes.index("blitz") if "blitz" in time_classes else 0)
bands = in_order(q("SELECT DISTINCT player_band FROM player_games")["player_band"].tolist(),
                 BAND_ORDER)
band_pick = st.sidebar.selectbox("Your rating band", bands, index=min(2, len(bands) - 1))
side_pick = st.sidebar.radio("You play as", ["white", "black"], horizontal=True)

# ------------------------------------------------------------------ 1. QUESTION
st.title("Which opening should you learn for your time control?")
st.markdown(
    "**Question.** For a given time control and rating band, which openings score better "
    "than the players' ratings predict?\n\n"
    "**Measure.** *Edge* = actual score minus the Elo-predicted score, compared with the "
    "average opening for the same colour and time control (this removes White's first-move "
    "advantage). +1.0 means 1 extra point per 100 games. Each game is counted for the side "
    "that **chose** the opening. Openings are ranked by the **lower 95% bound**, so a small "
    "lucky sample can't win.")

# ------------------------------------------------------------------ 2. DATA
st.header("1. The data")
kpi = q("""SELECT count(*) AS games, count(DISTINCT opening_family) AS openings,
                  count(DISTINCT time_class) AS time_classes
           FROM games""").iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Clean games", f"{kpi.games:,}")
c2.metric("Opening families", f"{kpi.openings:,}")
c3.metric("Time controls", f"{kpi.time_classes}")
if "played_at" in cols:   # only if your table has a timestamp column
    period = q("SELECT min(played_at)::DATE AS a, max(played_at)::DATE AS b FROM games").iloc[0]
    c4.metric("Period", f"{period.a} → {period.b}")

# Q1: is each cell big enough to trust?
q1 = q("""SELECT time_class, elo_band, count(*) AS games
          FROM games GROUP BY ALL""")
heat = (q1.pivot(index="time_class", columns="elo_band", values="games")
          .reindex(index=in_order(q1.time_class.unique(), TIME_CLASS_ORDER),
                   columns=in_order(q1.elo_band.unique(), BAND_ORDER)))
fig = px.imshow(heat, text_auto=",", aspect="auto", color_continuous_scale="Blues",
                labels=dict(x="Rating band (average of both players)", y="Time control",
                            color="Games"),
                title="Games per time control × rating band: is each cell big enough to trust?")
st.plotly_chart(fig, width="stretch")
st.caption("Cells with few games give noisy answers. Raise the loader's max games if a "
           "cell you care about is small.")

# ------------------------------------------------------------------ 3. MAIN ANSWER
st.header(f"2. Best openings: {tc_pick}, {band_pick}, as {side_pick}")
best = q("""
    SELECT time_class, player_band, side, opening_family, n,
           round(score, 3) AS score, round(edge, 3) AS edge,
           round(edge - 1.96 * se, 3) AS soe_low95,
           round(edge + 1.96 * se, 3) AS soe_high95,
           round(draw_rate, 3) AS draw_rate
    FROM opening_stats
    WHERE n >= $min_n AND time_class = $tc AND player_band = $band AND side = $side
    ORDER BY soe_low95 DESC
    LIMIT 10""", min_n=min_n, tc=tc_pick, band=band_pick, side=side_pick)

if best.empty:
    st.info(f"No opening has {min_n}+ games here. Lower the slider or load more games.")
else:
    top = best.iloc[0]
    verdict = "worth learning" if top.soe_low95 > 0 else "no clear edge yet, needs more games"
    st.success(f"**{top.opening_family}** has an edge of **{top.edge * 100:+.1f} pts** per 100 games"
               f" (n = {top.n:,}, lower bound {top.soe_low95 * 100:+.1f}) "
               f"→ {verdict}.")

    plot = best.sort_values("soe_low95")          # best ends up at the top of the chart
    fig = px.scatter(plot, x="edge", y="opening_family",
                     error_x=plot.soe_high95 - plot.edge,
                     error_x_minus=plot.edge - plot.soe_low95,
                     color_discrete_sequence=[SIDE_COLORS[side_pick]],
                     hover_data={"n": ":,", "score": ":.3f", "soe_low95": ":.3f",
                                 "draw_rate": ":.3f"},
                     labels={"edge": "Edge vs. average opening (with 95% range)",
                             "opening_family": ""},
                     title="Top 10 openings, ranked by the lower end of the 95% range")
    fig.add_vline(x=0, line_dash="dot", line_color="grey")
    fig.update_traces(marker_size=10)
    st.plotly_chart(fig, width="stretch")
    st.caption("A dot right of the dotted line means the opening beats the average opening. "
               "If the whole bar is right of the line, the edge is unlikely to be luck.")
    with st.expander("Table"):
        st.dataframe(best, width="stretch", hide_index=True)

# ------------------------------------------------------------------ 4. TIME CONTROL
st.header("3. Does the same opening work in bullet and rapid?")
st.caption("Classical is left out of this comparison: only ~6,000 games, too few to compare openings.")
q3 = q("""
    SELECT side, opening_family,
           count(*) FILTER (time_class = 'bullet') AS n_bullet,
           count(*) FILTER (time_class = 'blitz')  AS n_blitz,
           count(*) FILTER (time_class = 'rapid')  AS n_rapid,
           round(100 * avg(edge) FILTER (time_class = 'bullet'), 2) AS bullet,
           round(100 * avg(edge) FILTER (time_class = 'blitz'), 2)  AS blitz,
           round(100 * avg(edge) FILTER (time_class = 'rapid'), 2)  AS rapid,
           round(bullet - rapid, 2) AS bullet_minus_rapid
    FROM player_games WHERE side = $side GROUP BY ALL
    HAVING least(n_bullet, n_blitz, n_rapid) >= $min_n
    ORDER BY bullet_minus_rapid DESC""", min_n=min_n, side=side_pick)

if q3.empty:
    st.info("Not enough games in bullet, blitz and rapid. Lower the slider.")
else:
    rho = q3[["bullet", "rapid"]].corr(method="spearman").iloc[0, 1]
    st.metric("Rank correlation, bullet vs rapid (1 = same ranking)", f"{rho:.2f}",
              help=f"Spearman correlation over {len(q3)} openings played as {side_pick}.")

    # biggest gaps both ways: up to 6 that do better in bullet, 6 that do better in rapid
    show = (pd.concat([q3.head(6), q3.tail(6)]).drop_duplicates("opening_family")
              .sort_values("bullet_minus_rapid"))
    show["better in"] = show["bullet_minus_rapid"].gt(0).map({True: "bullet", False: "rapid"})
    fig = px.bar(show, x="bullet_minus_rapid", y="opening_family", orientation="h",
                 color="better in",
                 color_discrete_map={"bullet": TC_COLORS["bullet"], "rapid": TC_COLORS["blitz"]},
                 hover_data=["n_bullet", "n_rapid", "bullet", "rapid"],
                 labels={"bullet_minus_rapid": "Edge in bullet minus edge in rapid (pts per 100 games)",
                         "opening_family": ""},
                 title=f"As {side_pick}: openings that gain or lose the most going from rapid to bullet")
    fig.add_vline(x=0, line_color="grey")
    st.plotly_chart(fig, width="stretch")
    st.caption("Right = the opening works better in bullet than in rapid; "
               "left = better with more time on the clock.")

    # line view: one opening across the three time controls
    pick = st.multiselect("Compare openings across time controls",
                          q3.opening_family.tolist(), default=q3.opening_family.tolist()[:3])
    if pick:
        long = (q3[q3.opening_family.isin(pick)]
                .melt(id_vars="opening_family", value_vars=["bullet", "blitz", "rapid"],
                      var_name="time_class", value_name="edge"))
        fig = px.line(long, x="time_class", y="edge", color="opening_family", markers=True,
                      labels={"time_class": "", "edge": "Edge (pts per 100 games)",
                              "opening_family": "Opening"})
        fig.add_hline(y=0, line_dash="dot", line_color="grey")
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ 5. SHARP VS DRAWISH
st.header(f"4. Sharp or drawish? ({tc_pick})")
q4 = q("""
    SELECT time_class, opening_family, count(*) AS n,
           round(avg((white_score = 0.5)::INT), 3) AS draw_rate,
           round(avg((termination = 'Time forfeit')::INT), 3) AS time_forfeit_rate
    FROM games WHERE time_class = $tc
    GROUP BY ALL HAVING count(*) >= $min_n""", min_n=min_n, tc=tc_pick)

if q4.empty:
    st.info("Not enough games per opening here.")
elif "termination" not in cols:   # no termination column -> draw rate only
    show = pd.concat([q4.nsmallest(6, "draw_rate"), q4.nlargest(6, "draw_rate")]).drop_duplicates()
    fig = px.bar(show.sort_values("draw_rate"), x="draw_rate", y="opening_family", orientation="h",
                 color_discrete_sequence=[TC_COLORS.get(tc_pick, "#257de0")], hover_data=["n"],
                 labels={"draw_rate": "Draw rate", "opening_family": ""},
                 title="Most decisive (bottom) and most drawish (top) openings")
    fig.update_xaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
else:
    fig = px.scatter(q4, x="draw_rate", y="time_forfeit_rate", size="n", hover_name="opening_family",
                     color_discrete_sequence=[TC_COLORS.get(tc_pick, "#257de0")],
                     labels={"draw_rate": "Draw rate", "time_forfeit_rate": "Lost on time rate"},
                     title="Each bubble is an opening (size = games). Left = decisive, right = drawish")
    # label only the few most extreme openings, not every bubble
    edge = pd.concat([q4.nsmallest(3, "draw_rate"), q4.nlargest(3, "draw_rate")])
    for r in edge.itertuples():
        fig.add_annotation(x=r.draw_rate, y=r.time_forfeit_rate, text=r.opening_family,
                           showarrow=False, yshift=14, font_size=11)
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ 6. EVALS (optional)
if HAS_EVALS:
    st.header("5. What the engine says")
    e1, e2 = st.columns(2)

    # Q5: least blunder-prone openings in bullet
    q5 = q("""
        SELECT side, opening_family, count(*) AS n,
               round(avg(own_blunders), 2) AS own_blunders_15,
               round(avg(opp_blunders), 2) AS opp_blunders_15
        FROM player_games WHERE time_class = 'bullet' AND own_blunders IS NOT NULL
        GROUP BY ALL HAVING count(*) >= $min_n
        ORDER BY own_blunders_15 LIMIT 12""", min_n=min_n)
    if not q5.empty:
        q5["label"] = q5.opening_family + " (" + q5.side + ")"
        fig = px.bar(q5.sort_values("own_blunders_15", ascending=False),
                     x="own_blunders_15", y="label", orientation="h", color="side",
                     color_discrete_map=SIDE_COLORS, hover_data=["n", "opp_blunders_15"],
                     labels={"own_blunders_15": "Your blunders in first 15 moves (avg)", "label": ""},
                     title="Bullet: safest openings (fewest own blunders)")
        e1.plotly_chart(fig, width="stretch")

    # Q6: classical openings where the opponent goes wrong most
    q6 = q("""
        SELECT side, opening_family, count(*) AS n,
               round(avg(opp_blunders) - avg(own_blunders), 2) AS blunder_edge
        FROM player_games WHERE time_class = 'classical' AND own_blunders IS NOT NULL
        GROUP BY ALL HAVING count(*) >= $min_n
        ORDER BY blunder_edge DESC LIMIT 12""", min_n=min_n)
    if not q6.empty:
        q6["label"] = q6.opening_family + " (" + q6.side + ")"
        fig = px.bar(q6.sort_values("blunder_edge"), x="blunder_edge", y="label", orientation="h",
                     color="side", color_discrete_map=SIDE_COLORS, hover_data=["n"],
                     labels={"blunder_edge": "Opponent blunders minus yours (first 15 moves)",
                             "label": ""},
                     title="Classical: openings where the opponent goes wrong most")
        e2.plotly_chart(fig, width="stretch")

    # Q7: eval after move 5 -> 10 -> 15, White's view
    q7 = q("""
        SELECT opening_family, count(*) AS n,
               median(eval_after_5) AS "move 5", median(eval_after_10) AS "move 10",
               median(eval_after_15) AS "move 15"
        FROM games WHERE eval_after_10 IS NOT NULL AND time_class = $tc
        GROUP BY ALL HAVING count(*) >= $min_n
        ORDER BY n DESC LIMIT 6""", min_n=min_n, tc=tc_pick)
    if not q7.empty:
        long = q7.melt(id_vars=["opening_family", "n"], var_name="after", value_name="eval")
        fig = px.line(long, x="after", y="eval", color="opening_family", markers=True,
                      labels={"after": "", "eval": "Median eval (pawns, + = White better)",
                              "opening_family": "Opening"},
                      title=f"{tc_pick}: how the engine eval moves through the opening (6 most played)")
        fig.add_hline(y=0, line_dash="dot", line_color="grey")
        st.plotly_chart(fig, width="stretch")
else:
    st.caption("Engine-eval charts (blunders, eval after move 5/10/15) are hidden because "
               "the saved games have no evals. Turn on FETCH_EVALS in the notebook to add them.")

# ------------------------------------------------------------------ 7. RECOMMENDATIONS
st.header("Recommendations: the best opening for every cell")
recs = q("""
    SELECT time_class, player_band, side, opening_family, n,
           round(100 * edge, 1) AS edge_pts,
           round(100 * (edge - 1.96 * se), 1) AS low95_pts
    FROM opening_stats WHERE n >= $min_n
    QUALIFY row_number() OVER (PARTITION BY time_class, player_band, side
                               ORDER BY edge - 1.96 * se DESC) = 1""", min_n=min_n)
if recs.empty:
    st.info("No opening reached the minimum sample size.")
else:
    recs["verdict"] = recs.low95_pts.gt(0).map({True: "worth learning",
                                                False: "no clear edge yet"})
    recs["time_class"] = pd.Categorical(recs.time_class,
                                        in_order(recs.time_class.unique(), TIME_CLASS_ORDER), ordered=True)
    recs["player_band"] = pd.Categorical(recs.player_band,
                                         in_order(recs.player_band.unique(), BAND_ORDER), ordered=True)
    st.dataframe(recs.sort_values(["time_class", "player_band", "side"]),
                 width="stretch", hide_index=True)
    st.download_button("Download as CSV", recs.to_csv(index=False), "recommendations.csv")

st.markdown("**Limits.** One month of Lichess games; opening names come from Lichess's "
            "classifier; which side 'chose' an opening is decided from its name; classical has "
            "too few games to rank; the edge controls for rating gap and colour but not for "
            "player style or preparation (correlation, not causation).")