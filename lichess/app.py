"""
Which chess opening should you play for your time control?  (Lichess, January 2026)
==================================================================================
Streamlit dashboard for the capstone. Reads lichess_out/lichess.duckdb, which the
notebook (lichess_fixed.ipynb) creates. Close the notebook before starting the app,
otherwise the database file may be locked.

Run (from any folder):
    pip install "streamlit>=1.50" plotly duckdb pandas pyarrow
    python -m streamlit run app.py

The page is organised as a story, one tab per question:
    1. The answer            - three headline findings + a cheat sheet
    2. Find your opening     - pick your time control, rating and colour
    3. Bullet vs rapid       - does the best opening change with the clock?
    4. Why: the clock        - how games end in each time control
    5. Data & method         - where the numbers come from, and the limits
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
BLACK_EXTRA = ["Englund Gambit", "Benko Gambit", "Old Benoni", "Latvian Gambit", "Elephant Gambit"]

# Colours: one meaning each, used the same way on every chart
BLUE, RED, ORANGE, GREY = "#257de0", "#ec4647", "#f47230", "#9a9a9a"
SIDE_COLORS = {"White": BLUE, "Black": ORANGE}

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


if not DB_PATH.exists():
    st.error(f"Can't find {DB_PATH}. Open lichess_fixed.ipynb, press Run All, close the "
             "notebook, then start this app again.")
    st.stop()

# ---- numbers used in several tabs
totals = q("""SELECT count(*) AS games, count(DISTINCT opening_family) AS openings FROM games
              WHERE time_class IN ('bullet', 'blitz', 'rapid', 'classical')""").iloc[0]
clock = q("""
    SELECT time_class,
           100 * avg((termination = 'Time forfeit')::INT) AS lost_on_time,
           100 * avg((white_score = 0.5)::INT)            AS draws,
           count(*) AS games
    FROM games WHERE time_class IN ('bullet', 'blitz', 'rapid', 'classical')
    GROUP BY 1""")
clock["time_class"] = pd.Categorical(clock.time_class, ALL_TCS, ordered=True)
clock = clock.sort_values("time_class")

wide = (opening_table("time_class", "time_class IN ('bullet', 'blitz', 'rapid')", min_n=1000)
        .pivot_table(index=["side", "opening"], columns="time_class", values="edge")
        .dropna().reset_index())
rho = wide[["bullet", "rapid"]].corr(method="spearman").iloc[0, 1]
wide["bullet_minus_rapid"] = wide["bullet"] - wide["rapid"]
bullet_time = clock.set_index("time_class").loc["bullet", "lost_on_time"]
rapid_time = clock.set_index("time_class").loc["rapid", "lost_on_time"]


def label(r):
    return f"{r.opening} ({r.side[0]})"


def clean_axes(fig, height=420):
    fig.update_layout(template="simple_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(size=13), title_font=dict(size=16), legend_title_text="")
    fig.update_xaxes(showgrid=True, gridcolor="#eeeeee")
    return fig


# ================================================================== header
st.title("♞ Which chess opening should you play for your time control?")
st.markdown(f"Analysis of **{totals.games:,} rated Lichess games** (January 2026) across "
            f"**{totals.openings} openings**. Use the tabs below from left to right: "
            "each tab answers one question.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["① The answer", "② Find your opening", "③ Bullet vs rapid", "④ Why: the clock", "⑤ Data & method"])

# ================================================================== 1. THE ANSWER
with tab1:
    st.subheader("Three things the data shows")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rank correlation, bullet vs rapid", f"{rho:.2f}",
              help="1 = openings rank the same in both; 0 = no relation at all.")
    c1.markdown("**1. The best opening depends on the time control.** "
                "An opening's ranking in rapid tells you little about bullet.")
    c2.metric("Bullet games lost on time", f"{bullet_time:.0f}%")
    c2.markdown(f"**2. In bullet, the clock decides half the games** (vs {rapid_time:.0f}% in rapid). "
                "Playing fast and familiar matters more than the 'best' theory.")
    best_edge = wide[MAIN_TCS].max().max()
    c3.metric("Biggest edge of a popular opening", f"+{best_edge:.1f} pts",
              help="Extra points per 100 games compared with the average opening.")
    c3.markdown("**3. The effect is real but small.** "
                "The right opening adds about 1–3 points per 100 games.")

    st.divider()
    st.subheader("Cheat sheet: best opening for each time control")
    st.caption("All ratings combined. Openings with at least 1,000 games, ranked by the lower "
               "end of the 95% range so a lucky small sample can't win. Number = extra points "
               "per 100 games compared with the average opening for that colour.")
    best = opening_table("time_class", "time_class IN ('bullet', 'blitz', 'rapid')", min_n=1000)
    best = best.sort_values("low95", ascending=False).groupby(["time_class", "side"]).head(1)
    best["pick"] = best.opening + "  (+" + best.edge.round(1).astype(str) + ")"
    sheet = (best.pivot(index="time_class", columns="side", values="pick")
                 .reindex(MAIN_TCS)[["White", "Black"]]
                 .rename(columns={"White": "Play as White", "Black": "Play as Black"}))
    sheet.index = sheet.index.str.capitalize()
    sheet.index.name, sheet.columns.name = "Time control", None
    sheet.loc["Classical"] = ["not enough games to rank", "not enough games to rank"]
    st.table(sheet)
    safe = wide[(wide[MAIN_TCS] > 0).all(axis=1)].sort_values("rapid", ascending=False)
    if not safe.empty:
        st.success("**Safe picks, above average in bullet, blitz and rapid:** "
                   + ", ".join(label(r) for r in safe.itertuples()) + ".")

# ================================================================== 2. FIND YOUR OPENING
with tab2:
    st.subheader("Find the best opening for you")
    f1, f2, f3, f4 = st.columns([1, 1.4, 1, 1.2])
    tc_pick = f1.selectbox("Time control", ALL_TCS, index=1)
    band_pick = f2.selectbox("Your rating", BAND_ORDER, index=2)
    side_pick = f3.radio("You play as", ["White", "Black"], horizontal=True)
    min_n = f4.select_slider("Min games per opening", [100, 200, 300, 500, 1000], value=300,
                             help="Fewer games = more openings shown, but less reliable.")

    mine = (opening_table("time_class, player_band",
                          "time_class = $tc AND player_band = $band AND side = $side",
                          min_n=min_n, tc=tc_pick, band=band_pick, side=side_pick)
            .sort_values("low95", ascending=False).head(10))

    if mine.empty:
        st.info(f"No opening has {min_n}+ games for this group. Lower 'Min games' "
                "(classical and beginner groups are small).")
    else:
        top = mine.iloc[0]
        if top.low95 > 0:
            st.success(f"**Play the {top.opening}.** It scores **{top.edge:+.1f} points per 100 games** "
                       f"more than the average {side_pick} opening for {band_pick} players in "
                       f"{tc_pick} ({top.games:,} games), and the whole 95% range is above zero.")
        else:
            st.warning(f"**{top.opening}** comes out on top ({top.edge:+.1f} pts, {top.games:,} games), "
                       "but its 95% range includes zero, so it could be luck. "
                       "No opening is clearly better here.")

        plot = mine.sort_values("low95")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=plot.edge, y=plot.opening, mode="markers",
            marker=dict(size=12, color=[BLUE if v > 0 else GREY for v in plot.low95]),
            error_x=dict(type="data", symmetric=False, array=plot.high95 - plot.edge,
                         arrayminus=plot.edge - plot.low95, color="#bbbbbb", thickness=2),
            customdata=plot[["games", "low95", "high95"]],
            hovertemplate="<b>%{y}</b><br>edge %{x:+.1f} pts<br>95%% range %{customdata[1]:+.1f} "
                          "to %{customdata[2]:+.1f}<br>%{customdata[0]:,} games<extra></extra>"))
        fig.add_vline(x=0, line_dash="dot", line_color=GREY)
        fig.update_layout(title=f"Top {len(plot)} openings: {tc_pick}, {band_pick}, as {side_pick}",
                          xaxis_title="Edge vs. average opening (points per 100 games)")
        st.plotly_chart(clean_axes(fig, 80 + 38 * len(plot)), width="stretch")

    with st.expander("How to read this chart"):
        st.markdown("""
- Each **dot** is an opening; further right = scores better than the average opening.
- The **line** through the dot is the 95% range: where the true value probably lies.
- **Blue** = the whole range is right of zero, so the edge is very unlikely to be luck.
  **Grey** = the range crosses zero, so we can't be sure.
- Openings are sorted by the left end of the range, so a small lucky sample can't come first.
""")

# ================================================================== 3. BULLET VS RAPID
with tab3:
    st.subheader("Does the best opening change when the clock gets faster?")
    st.markdown(f"Each dot is one of **{len(wide)} openings** with 1,000+ games in bullet, "
                "blitz **and** rapid. If openings did equally well in both, the dots would "
                f"sit on the dashed line. They're spread out: rank correlation **{rho:.2f}**.")

    lim = max(abs(wide[["bullet", "rapid"]].to_numpy()).max(), 1) + 0.5
    fig = px.scatter(wide, x="rapid", y="bullet", color="side", color_discrete_map=SIDE_COLORS,
                     hover_name="opening", hover_data={"side": False, "bullet": ":+.1f",
                                                      "rapid": ":+.1f", "blitz": ":+.1f"},
                     labels={"rapid": "Edge in rapid (pts per 100 games)",
                             "bullet": "Edge in bullet (pts per 100 games)"})
    fig.update_traces(marker=dict(size=11, line=dict(width=1.5, color="white")))
    fig.add_shape(type="line", x0=-lim, y0=-lim, x1=lim, y1=lim, line=dict(dash="dash", color=GREY))
    fig.add_hline(y=0, line_color="#e5e5e5"); fig.add_vline(x=0, line_color="#e5e5e5")
    notable = pd.concat([wide.nlargest(3, "bullet_minus_rapid"), wide.nsmallest(3, "bullet_minus_rapid"),
                         wide.nlargest(2, "rapid")]).drop_duplicates("opening")
    for r in notable.itertuples():
        fig.add_annotation(x=r.rapid, y=r.bullet, text=r.opening, showarrow=False, yshift=14,
                           font=dict(size=12))
    fig.update_xaxes(range=[-lim, lim]); fig.update_yaxes(range=[-lim, lim])
    fig.update_layout(title="Edge in rapid vs. edge in bullet")
    st.plotly_chart(clean_axes(fig, 560), width="stretch")
    st.caption("Top-left = better in bullet than rapid. Bottom-right = better in rapid. "
               "Top-right = good in both. Hover over any dot for its numbers.")

    st.divider()
    st.subheader("Biggest winners and losers when you switch from rapid to bullet")
    movers = pd.concat([wide.nsmallest(6, "bullet_minus_rapid"),
                        wide.nlargest(6, "bullet_minus_rapid")]).drop_duplicates("opening")
    movers = movers.sort_values("bullet_minus_rapid")
    movers["label"] = movers.apply(label, axis=1)
    movers["better in"] = movers.bullet_minus_rapid.gt(0).map({True: "bullet", False: "rapid"})
    fig = px.bar(movers, x="bullet_minus_rapid", y="label", orientation="h", color="better in",
                 color_discrete_map={"bullet": BLUE, "rapid": RED},
                 hover_data={"label": False, "bullet": ":+.1f", "rapid": ":+.1f",
                             "bullet_minus_rapid": ":+.1f", "better in": False},
                 labels={"bullet_minus_rapid": "Edge in bullet minus edge in rapid (pts per 100 games)",
                         "label": ""})
    fig.add_vline(x=0, line_color=GREY)
    st.plotly_chart(clean_axes(fig, 460), width="stretch")
    st.caption("(W) = White's opening, (B) = Black's opening. "
               "Blue bars: switch to these for bullet. Red bars: save these for slower games.")

    with st.expander("Compare any openings across bullet, blitz and rapid"):
        options = sorted(wide.apply(label, axis=1))
        default = [o for o in ["Scandinavian Defense (B)", "Caro-Kann Defense (B)",
                               "Queen's Gambit (W)"] if o in options] or options[:3]
        pick = st.multiselect("Openings", options, default=default)
        if pick:
            sel = wide[wide.apply(label, axis=1).isin(pick)].copy()
            sel["label"] = sel.apply(label, axis=1)
            long = sel.melt(id_vars="label", value_vars=MAIN_TCS, var_name="time control",
                            value_name="edge")
            fig = px.line(long, x="time control", y="edge", color="label", markers=True,
                          labels={"edge": "Edge (pts per 100 games)", "label": ""})
            fig.add_hline(y=0, line_dash="dot", line_color=GREY)
            st.plotly_chart(clean_axes(fig, 380), width="stretch")

# ================================================================== 4. WHY: THE CLOCK
with tab4:
    st.subheader("Why bullet is different: the clock decides the game")
    st.markdown(f"In bullet, **{bullet_time:.0f}%** of games end because someone ran out of time, "
                f"against **{rapid_time:.0f}%** in rapid. So in fast games an opening you can play "
                "quickly and confidently is worth more than the theoretically best one.")
    k1, k2 = st.columns(2)
    fig = px.bar(clock, x="time_class", y="lost_on_time", text=clock.lost_on_time.round(0).astype(int).astype(str) + "%",
                 labels={"time_class": "", "lost_on_time": "Games lost on time (%)"},
                 color_discrete_sequence=[BLUE])
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(title="Games lost on time")
    fig.update_yaxes(range=[0, max(clock.lost_on_time) * 1.2])
    k1.plotly_chart(clean_axes(fig, 380), width="stretch")
    fig = px.bar(clock, x="time_class", y="draws", text=clock.draws.round(1).astype(str) + "%",
                 labels={"time_class": "", "draws": "Draws (%)"}, color_discrete_sequence=[GREY])
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(title="Draws")
    fig.update_yaxes(range=[0, max(clock.draws) * 1.3])
    k2.plotly_chart(clean_axes(fig, 380), width="stretch")
    st.caption("Faster games are more decisive: fewer draws, and far more games decided by the clock.")

# ================================================================== 5. DATA & METHOD
with tab5:
    st.subheader("Where the numbers come from")
    st.markdown(f"""
**Data.** {totals.games:,} rated games from the Lichess open database (January 2026), after
removing abandoned games and games with missing ratings or opening names.
UltraBullet and correspondence are left out.

**Who "plays" an opening.** Each game counts once, for the side that **chose** the opening:
Black for *Defenses* (Sicilian, French, Caro-Kann…), White for the rest.
*Gambit Accepted/Declined* is merged into the gambit, because the opponent chooses that part.

**Edge.** Actual result minus the result the rating gap predicts, compared with the average
opening for the same colour and time control. This removes the effect of rating differences
and White's first-move advantage. **+1.0 = one extra point per 100 games.**

**Confidence.** Openings are ranked by the lower end of their 95% range, and need a minimum
number of games, so small lucky samples can't win.
""")
    grid = q("""SELECT time_class, player_band, count(*) AS games FROM player_games GROUP BY ALL""")
    grid = (grid.pivot(index="time_class", columns="player_band", values="games")
                .reindex(index=ALL_TCS, columns=BAND_ORDER))
    fig = px.imshow(grid, text_auto=",", aspect="auto", color_continuous_scale="Blues",
                    labels=dict(x="", y="", color="Games"))
    fig.update_layout(title="Games per time control and rating band (small cells = less reliable)")
    fig.update_coloraxes(showscale=False)
    st.plotly_chart(clean_axes(fig, 320), width="stretch")

    st.markdown("""
**Limits.**
- One month of games; results could differ in other months.
- Classical has only ~6,000 games, too few to rank openings.
- Which side "chose" an opening is decided from its name, so a few could be on the wrong side.
- Correlation, not causation: players who pick an opening may differ in other ways (e.g. preparation).
""")
    recs = opening_table("time_class, player_band", min_n=300)
    recs = (recs.sort_values("low95", ascending=False)
                .groupby(["time_class", "player_band", "side"]).head(1)
                .assign(verdict=lambda d: d.low95.gt(0).map({True: "worth learning",
                                                              False: "could be luck"}))
                .round({"edge": 1, "low95": 1, "high95": 1}))
    recs["time_class"] = pd.Categorical(recs.time_class, ALL_TCS, ordered=True)
    recs["player_band"] = pd.Categorical(recs.player_band, BAND_ORDER, ordered=True)
    with st.expander("Full table: best opening for every time control × rating × colour"):
        st.dataframe(recs.sort_values(["time_class", "player_band", "side"]),
                     width="stretch", hide_index=True)
        st.download_button("Download as CSV", recs.to_csv(index=False), "recommendations.csv")
