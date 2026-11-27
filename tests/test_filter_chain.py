"""The four-step Kv2.1 chain: the step order, and the column matching that differs by cohort."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "filter_stats"))

import channels  # noqa: E402
import filter_chain as fc  # noqa: E402


def _cohort(residue_405: str = "LEU", g377: float = 12.0, interface: float = 20.0) -> pd.DataFrame:
    """Two trajectories of two recycles each, everything well inside every cutoff."""
    rows = []
    for seed in (1, 2):
        for recycle in (0, 1):
            row = {"pdb_file": f"out/model_1_seed_{seed}.r{recycle}.pdb"}
            for a, b in itertools.combinations("ABCD", 2):
                row[f"CA_CA_{a}_GLY377_CA-{b}_GLY377_CA"] = g377
                row[f"CA_CA_{a}_{residue_405}405_CA-{b}_{residue_405}405_CA"] = 16.0
            for chain in "ABCD":
                for first, second in (("LYS429", "ASN181"), ("LYS429", "VAL184"),
                                      ("GLU425", "ASN181"), ("GLU425", "VAL184"),
                                      ("LYS422", "ASN181"), ("LYS422", "VAL184")):
                    row[f"CA_CA_{chain}_{first}_CA-{chain}_{second}_CA"] = interface
            rows.append(row)
    return pd.DataFrame(rows)


def _convergence(representative_recycle: int = 0) -> pd.DataFrame:
    """A manifest whose all-OK-3 representative is `representative_recycle`.

    The chain recomputes the selection from the transitions, so the fixture carries them: a recycle
    before the intended representative moved further than 3 A, the rest moved 1 A."""
    rows = []
    for seed in (1, 2):
        for recycle in (0, 1):
            rows.append({"pdb_file": f"model_1_seed_{seed}.r{recycle}.pdb",
                         "seed": seed, "model_number": 1, "recycle_number": float(recycle),
                         "is_base": "False",
                         "rmsd_to_previous_available": (
                             1.0 if recycle >= representative_recycle else 9.0),
                         "aligned_coverage_to_previous": 1.0})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("residue", ["LEU", "ALA"])
def test_ring_columns_match_by_position_not_residue_name(residue):
    """Position 405 is LEU405 in the wild type and ALA405 in L403A; both cohorts must resolve."""
    found = fc.ring_columns(_cohort(residue), 405)
    assert len(found) == 6
    assert all(f"{residue}405" in column for column in found)


def test_ring_columns_refuses_a_position_that_is_not_there():
    with pytest.raises(KeyError):
        fc.ring_columns(_cohort(), 999)


def test_recycle_zero_can_be_the_representative():
    """Nothing in the chain may special-case recycle 0: when the transitions make it the all-OK-3
    representative, it is kept and judged like any other recycle."""
    kept, counts = fc.apply_convergence(_cohort(), _convergence(representative_recycle=0))
    assert counts["trajectories_out"] == 2
    assert kept.loc[kept.is_representative, "model_file"].str.endswith(".r0.pdb").all()


def test_g377_ring_rejects_the_whole_trajectory():
    """One recycle past the cutoff takes its trajectory with it, as the published rule has it."""
    frame = _cohort()
    frame.loc[0, "CA_CA_A_GLY377_CA-B_GLY377_CA"] = 25.0          # seed 1, recycle 0 only
    kept, _ = fc.apply_convergence(frame, _convergence())
    kept, counts = fc.apply_filter_ring(kept, fc.get_channel("Kv2.1"))
    assert counts["trajectories_rejected"] == 1
    assert set(kept.trajectory) == {"model_1_seed_2.pdb"}


def test_the_interface_qc_sees_the_whole_trajectory():
    """The step order exists so this works: one bad recycle rejects the trajectory, including the
    recycles that look fine. A topology screen run first would have deleted the bad one."""
    frame = _cohort()
    frame.loc[1, "CA_CA_A_LYS429_CA-A_ASN181_CA"] = 31.0          # seed 1, recycle 1 only
    result = fc.run_chain(
        frame, _convergence(),
        topology_verdicts=pd.DataFrame({
            "model_file": [f"model_1_seed_{s}.r0.pdb" for s in (1, 2)],
            "topology_ok": ["True", "True"], "error": ["", ""]}),
        label="synthetic")
    assert result.counts["interface_qc"]["trajectories_rejected"] == 1
    assert list(result.representatives.trajectory) == ["model_1_seed_2.pdb"]


def test_topology_judges_the_representative_only():
    verdicts = pd.DataFrame({"model_file": ["model_1_seed_1.r0.pdb", "model_1_seed_2.r0.pdb"],
                             "topology_ok": ["False", "True"], "error": ["", ""]})
    result = fc.run_chain(_cohort(), _convergence(), topology_verdicts=verdicts, label="synthetic")
    assert result.counts["topology"] == {"representatives_in": 2, "representatives_out": 1,
                                         "could_not_judge": 0}
    assert result.counts["surviving_trajectories"] == 1
    assert set(result.retained.trajectory) == {"model_1_seed_2.pdb"}


def test_a_representative_with_no_verdict_is_an_error_not_a_silent_pass():
    verdicts = pd.DataFrame({"model_file": ["model_1_seed_1.r0.pdb"], "topology_ok": ["True"],
                             "error": [""]})
    with pytest.raises(KeyError):
        fc.run_chain(_cohort(), _convergence(), topology_verdicts=verdicts, label="synthetic")


def test_the_experimental_structures_pass_the_topology_screen():
    """8SD3 and 8SDA both pass: the screen is a misfold detector, not a WT/mutant discriminator."""
    folder = REPO_ROOT / "kv21" / "experimental"
    paths = {p.name: p for p in sorted(folder.glob("8SD*.pdb"))}
    if len(paths) < 2:
        pytest.skip("the experimental structures are not available here")
    verdicts = fc.judge_topology(paths, segments=fc.SEGMENTS_EXPERIMENTAL)
    assert list(verdicts.error) == ["", ""]
    assert verdicts.topology_ok.all()


# =========================================================================== the other two channels

def test_pseudo_tetramer_ring_columns_resolve_either_way_round():
    """Nav1.5 and Cav1.2 name a ring column by a pair of residues, in whichever order."""
    chan = fc.get_channel("Cav1.2")
    frame = pd.DataFrame({f"CA_{a}_CA-{b}_CA": [10.0] for a, b in
                          itertools.combinations(chan.ring_residues, 2)})
    assert len(fc.filter_ring_columns(frame, chan)) == 6
    flipped = frame.rename(columns={"CA_GLU363_CA-GLU706_CA": "CA_GLU706_CA-GLU363_CA"})
    assert len(fc.filter_ring_columns(flipped, chan)) == 6


def test_every_channel_has_four_subunits_worth_of_segments():
    for name in ("Kv2.1", "Nav1.5", "Cav1.2"):
        chan = fc.get_channel(name)
        assert len(chan.segments) * len(chan.chains) == 4, name
        for table in chan.segments:
            assert set(table) >= {"S1", "S4", "S5", "S6_upper", "S6_lower"}


def test_the_screen_runs_on_a_cav12_pseudo_tetramer():
    """One chain with four repeat tables is the shape Nav1.5 and Cav1.2 models have. 8WE6's lower
    S6 ring reads about 86/90/92/93 degrees with these segments, so it passes the box check."""
    path = REPO_ROOT / "cav12" / "experimental" / "8WE6.pdb"
    if not path.exists():
        pytest.skip("8WE6 is not available here")
    verdicts = fc.judge_topology({path.name: path}, chan=fc.get_channel("Cav1.2"))
    row = verdicts.iloc[0]
    assert row.error == ""
    assert row.wiring == 4 and row.s6_on_own_s5 == 4
    assert bool(row.topology_ok)


# ---------------------------------------------------------------- the generalized interface check

def test_s6_linker_contact_holds_in_every_experimental_structure():
    """The gate's own S4-S5 linker is a close contact in all three channels, well under the cutoff."""
    cases = {"Kv2.1": ("kv21", ("8SD3", "8SDA", "9O10", "9O11", "9O12", "9O13")),
             "Cav1.2": ("cav12", ("8WE6", "8HLP")),
             "Nav1.5": ("nav15", ("7DTC", "6UZ3", "7FBS", "8T6L", "8VYJ", "8VYK"))}
    seen = 0
    for name, (folder, entries) in cases.items():
        chan = channels.channel(name)
        for entry in entries:
            path = REPO_ROOT / folder / "experimental" / f"{entry}.pdb"
            if not path.exists():
                continue
            values = fc.s6_linker_distances(path, chan, segments=chan.experimental_segments())
            # Not `if v == v`: a NaN here means the structure was not measured at all, which is how
            # a numbering mistake passes itself off as a clean result.
            assert all(v == v for v in values), f"{name} {entry} unmeasured: {values}"
            seen += 1
            assert max(values) < chan.s6_linker_max_A, f"{name} {entry}: {values}"
    # A check that rejects nothing because it measured nothing would otherwise pass quietly.
    assert seen == 14, f"only {seen} experimental structures were actually measured"


def test_experimental_numbering_is_not_one_offset_for_nav15():
    """The construct's offset against 7DTC is piecewise, and differs either side of repeat II's filter.

    Measuring a solved structure in the models' numbering is the quiet way to get this wrong: for
    Kv2.1 it gives the right answer anyway, so only Nav1.5 catches it."""
    chan = channels.channel("Nav1.5")
    path = REPO_ROOT / "nav15" / "experimental" / "7DTC.pdb"
    right = fc.s6_linker_distances(path, chan, segments=chan.experimental_segments())
    wrong = fc.s6_linker_distances(path, chan)
    assert all(v == v for v in right)
    assert any(v != v for v in wrong), "the model numbering should not even resolve on 7DTC"


def test_s6_linker_qc_rejects_the_whole_trajectory():
    """One recycle over the cutoff takes its trajectory with it, as the published check does."""
    frame = pd.DataFrame({
        "model_file": ["a.r0.pdb", "a.r1.pdb", "b.r0.pdb", "b.r1.pdb"],
        "trajectory": ["a.pdb", "a.pdb", "b.pdb", "b.pdb"]})
    measures = pd.DataFrame({"pdb_file": ["a.r0.pdb", "a.r1.pdb", "b.r0.pdb", "b.r1.pdb"],
                             "s6_linker_max_A": [6.0, 19.0, 6.1, 6.2]})
    kept, counts = fc.apply_s6_linker_qc(frame, measures, threshold_A=12.0)
    assert set(kept["trajectory"]) == {"b.pdb"}
    assert counts["trajectories_rejected"] == 1 and counts["models_rejected"] == 2


def test_the_generalized_interface_step_runs_in_the_chain():
    """`s6_linker` rejects on the measure table the way `published` rejects on the distance table."""
    verdicts = pd.DataFrame({"model_file": [f"model_1_seed_{s}.r0.pdb" for s in (1, 2)],
                             "topology_ok": ["True", "True"], "error": ["", ""]})
    measures = pd.DataFrame({
        "pdb_file": [f"model_1_seed_{s}.r{r}.pdb" for s in (1, 2) for r in (0, 1)],
        "s6_linker_max_A": [6.0, 18.0, 6.1, 6.2]})          # seed 1 lets go at recycle 1
    result = fc.run_chain(_cohort(), _convergence(), topology_verdicts=verdicts,
                          interface_measures=measures, interface_mode="s6_linker",
                          label="synthetic")
    assert result.counts["interface_mode"] == "s6_linker"
    assert result.counts["s6_linker_qc"]["trajectories_rejected"] == 1
    assert result.counts["interface_qc"]["trajectories_rejected"] == 0
    assert list(result.representatives.trajectory) == ["model_1_seed_2.pdb"]


def test_both_interface_forms_can_run_together():
    """`both` is how the sweep asks whether the two checks catch the same trajectories."""
    frame = _cohort()
    frame.loc[1, "CA_CA_A_LYS429_CA-A_ASN181_CA"] = 31.0          # seed 1 fails the published check
    verdicts = pd.DataFrame({"model_file": [f"model_1_seed_{s}.r0.pdb" for s in (1, 2)],
                             "topology_ok": ["True", "True"], "error": ["", ""]})
    measures = pd.DataFrame({
        "pdb_file": [f"model_1_seed_{s}.r{r}.pdb" for s in (1, 2) for r in (0, 1)],
        "s6_linker_max_A": [6.0, 6.0, 6.1, 6.2]})                 # and nothing fails the new one
    result = fc.run_chain(frame, _convergence(), topology_verdicts=verdicts,
                          interface_measures=measures, interface_mode="both", label="synthetic")
    assert result.counts["s6_linker_qc"]["trajectories_rejected"] == 0
    assert result.counts["interface_qc"]["trajectories_rejected"] == 1
    assert result.counts["surviving_trajectories"] == 1


def test_the_manifests_own_verdict_columns_are_not_trusted():
    """The published convergence script wrote `all_ok` and `earliest_converged_selected` at a 5 A
    threshold with the representative's own incoming transition exempt, which picks recycles that
    the next pass abandons. The chain recomputes the all-OK-3 selection and ignores those columns."""
    convergence = _convergence(representative_recycle=1)
    convergence["all_ok"] = "True"                                 # the 5 A verdict: keep everything
    convergence["earliest_converged_selected"] = [                 # the 5 A verdict: represent at r0
        str(name.endswith(".r0.pdb")) for name in convergence["pdb_file"]]

    kept, counts = fc.apply_convergence(_cohort(), convergence)

    assert counts["threshold_A"] == 3.0
    assert kept.loc[kept.is_representative, "model_file"].str.endswith(".r1.pdb").all()
    assert not kept["model_file"].str.endswith(".r0.pdb").any()
