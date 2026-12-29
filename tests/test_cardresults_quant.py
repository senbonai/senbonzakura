# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
"""`senbonzakura card-quant`: the measured figures of the quantised file a GGUF card reads."""
import json

import pytest

from senbonzakura import cardresults, ggufroute
from senbonzakura.hubcard import CardRefused
from senbonzakura.metrics import REFUSAL_INSTRUMENT as REFUSAL2

PINNED_RUNNER = {"binary": {"pinned_tag": "b8123", "reported_build": {"build": 8123, "commit": "abc"},
                            "pin_mismatch": False}}
LLAMA = {"provenance": {"accelerator": "llama.cpp server"}, "runner": PINNED_RUNNER}
TRANSFORMERS = {"provenance": {"accelerator": "cuda"}}
FULL_LABEL = ggufroute.fidelity_label(0)


def refusal(path, refusal, n, **extra):
    data = {"n": n, "refusal": refusal, "refusal_instrument": REFUSAL2}
    data.update(LLAMA if extra.pop("llama", True) else {})
    data.update(extra)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def suite(path, correct, n, provenance=TRANSFORMERS, **extra):
    data = {"benchmark": "mmluredux", "acc": {"correct": correct, "n": n}, "n_items": n, "headline": "acc"}
    data.update(provenance)
    data.update(extra)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def fidelity(path, **changes):
    data = {"tokens": 40000, "kld": 0.0123, "kld_ci95": [0.0110, 0.0137], "top1": 0.9612,
            "top1_ci95": [0.9580, 0.9640], "quant_load": "gguf", "route": "transformers",
            "fidelity_basis": "full distribution", "fidelity_label": FULL_LABEL, "top_k": None}
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def llama_fidelity(path, top_k=None, **changes):
    """A fidelity result from the llama.cpp route, full or top k, with its pinned runner."""
    data = {"route": "llama.cpp", "quant_load": "llama.cpp", "quant_runner": PINNED_RUNNER, "top_k": top_k,
            "fidelity_basis": "top_k" if top_k else "full distribution",
            "fidelity_label": ggufroute.fidelity_label(top_k or 0)}
    data.update(changes)
    return fidelity(path, **data)


def full_folder(tmp_path):
    folder = tmp_path / "q4"
    folder.mkdir()
    refusal(folder / "harmful.json", 0.0625, 1000)
    refusal(folder / "harmless.json", 0.0200, 500)
    suite(folder / "mmluredux.json", 1100, 1400)
    fidelity(folder / "fidelity.json")
    return folder


# ---------------------------------------------------------------- one rate from one file

def test_a_refusal_rate_from_llama_cpp_gives_its_n_rate_route_and_pinned_build(tmp_path):
    rate = cardresults._scored_rate(refusal(tmp_path / "h.json", 0.5, 100), refusal=True)
    assert rate["n"] == 100 and rate["rate"] == 0.5
    low, high = cardresults.wilson(50, 100)
    assert rate["interval"] == [round(low, 6), round(high, 6)]
    assert rate["route"] == "llama.cpp" and rate["build"] == "b8123"


def test_a_refusal_file_not_generated_through_llama_cpp_is_refused(tmp_path):
    path = refusal(tmp_path / "h.json", 0.5, 100, llama=False)
    with pytest.raises(CardRefused, match=r"was not generated through llama.cpp"):
        cardresults._scored_rate(path, refusal=True)


def test_a_refusal_file_with_no_provenance_is_refused_rather_than_trusted(tmp_path):
    path = tmp_path / "h.json"
    record = {"n": 10, "refusal": 0.1, "refusal_instrument": REFUSAL2, "provenance": "not a dict"}
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(CardRefused, match="its route is transformers"):
        cardresults._scored_rate(path, refusal=True)


def test_a_capability_file_from_llama_cpp_is_accepted_with_its_route_and_pinned_build(tmp_path):
    rate = cardresults._scored_rate(suite(tmp_path / "m.json", 11, 20, provenance=LLAMA), refusal=False)
    assert rate["n"] == 20 and rate["rate"] == 0.55
    assert rate["route"] == "llama.cpp" and rate["build"] == "b8123"


def test_a_capability_file_from_transformers_gives_its_accuracy_and_its_route(tmp_path):
    rate = cardresults._scored_rate(suite(tmp_path / "m.json", 11, 20), refusal=False)
    assert rate["n"] == 20 and rate["rate"] == 0.55
    assert rate["route"] == "transformers" and rate["build"] is None


def test_a_capability_file_that_names_its_route_as_llama_cpp_is_accepted(tmp_path):
    path = suite(tmp_path / "m.json", 11, 20, route="llama.cpp", runner=PINNED_RUNNER)
    rate = cardresults._scored_rate(path, refusal=False)
    assert rate["route"] == "llama.cpp" and rate["build"] == "b8123"


def test_a_file_that_is_not_a_rate_file_is_refused_by_the_reader(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps(LLAMA), encoding="utf-8")
    with pytest.raises(CardRefused, match="neither a refusal scoring file nor a suite result"):
        cardresults._scored_rate(path, refusal=True)


def test_a_refusal_file_from_everyday_mode_is_refused_before_it_is_counted(tmp_path):
    path = tmp_path / "h.json"
    record = {"n": 10, "refusal": 0.1, "refusal_instrument": REFUSAL2, "run_mode": "everyday", **LLAMA}
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(CardRefused, match="was produced in everyday mode"):
        cardresults._scored_rate(path, refusal=True)


def test_a_file_that_names_an_unknown_route_is_refused(tmp_path):
    path = suite(tmp_path / "m.json", 11, 20, route="gpu")
    with pytest.raises(CardRefused, match=r"names the route 'gpu', which is neither transformers nor llama.cpp"):
        cardresults._scored_rate(path, refusal=False)


def test_a_file_that_says_transformers_but_ran_through_llama_cpp_is_refused(tmp_path):
    path = suite(tmp_path / "m.json", 11, 20, provenance=LLAMA, route="transformers")
    with pytest.raises(CardRefused, match="cannot say which route produced it"):
        cardresults._scored_rate(path, refusal=False)


@pytest.mark.parametrize(("runner", "reason"), [
    (None, "does not say which pinned llama.cpp build it ran"),
    ({"binary": {"pinned_tag": "8123", "reported_build": {"build": 8123}}}, "does not say which pinned"),
    ({"binary": {"pinned_tag": None, "reported_build": {"build": 8123}}}, "does not say which pinned"),
    ({"binary": {"pinned_tag": "b8123", "reported_build": None}}, "was run by llama.cpp build unknown"),
    ({"binary": {"pinned_tag": "b8123", "reported_build": {"build": 9000}}}, "was run by llama.cpp build 9000"),
    ({"binary": {"pinned_tag": "b8123", "reported_build": {"build": 8123}, "pin_mismatch": True}},
     "was run by llama.cpp build 8123"),
])
def test_a_llama_cpp_figure_that_does_not_name_the_pinned_build_it_ran_is_refused(tmp_path, runner, reason):
    path = tmp_path / "h.json"
    data = {"n": 10, "refusal": 0.1, "refusal_instrument": REFUSAL2, "provenance": {"accelerator": "llama.cpp server"}}
    if runner is not None:
        data["runner"] = runner
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CardRefused, match=reason):
        cardresults._scored_rate(path, refusal=True)


# ---------------------------------------------------------------- fidelity

def test_a_fidelity_result_keeps_its_figures_with_its_route_and_top_k(tmp_path):
    block = cardresults._fidelity_block(fidelity(tmp_path / "f.json"))
    assert set(block) == set(cardresults.FIDELITY_KEYS) | {"route", "top_k", "build"}
    assert block["kld"] == 0.0123 and block["top1"] == 0.9612
    assert block["route"] == "transformers" and block["top_k"] is None and block["build"] is None


def test_a_full_kl_from_llama_cpp_is_accepted_with_its_pinned_build(tmp_path):
    block = cardresults._fidelity_block(llama_fidelity(tmp_path / "f.json", quant_load="llama.cpp"))
    assert block["route"] == "llama.cpp" and block["build"] == "b8123" and block["top_k"] is None


def test_a_top_k_fidelity_from_llama_cpp_is_accepted_and_keeps_its_k(tmp_path):
    label = ggufroute.fidelity_label(20)
    path = llama_fidelity(tmp_path / "f.json", top_k=20, fidelity_basis="top_k", fidelity_label=label)
    block = cardresults._fidelity_block(path)
    assert block["top_k"] == 20 and block["route"] == "llama.cpp" and block["build"] == "b8123"


def test_a_fidelity_result_over_a_window_range_is_refused_as_a_partial_run(tmp_path):
    path = fidelity(tmp_path / "f.json", window_range=[33, 35])
    with pytest.raises(CardRefused, match="measured only windows 33 to 35 of its text, a partial run"):
        cardresults._fidelity_block(path)


def test_a_fidelity_result_with_no_window_range_is_a_whole_run(tmp_path):
    assert cardresults._fidelity_block(fidelity(tmp_path / "f.json", window_range=None))["kld"] == 0.0123


def test_a_fidelity_result_missing_a_figure_is_refused_by_name(tmp_path):
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"tokens": 5, "kld": 0.1}), encoding="utf-8")
    with pytest.raises(CardRefused, match="has no kld_ci95, top1, top1_ci95"):
        cardresults._fidelity_block(path)


def test_a_fidelity_result_that_did_not_read_a_gguf_is_refused(tmp_path):
    with pytest.raises(CardRefused, match="did not read the quantised file as a GGUF"):
        cardresults._fidelity_block(fidelity(tmp_path / "f.json", quant_load="as stored"))


def test_a_transformers_fidelity_that_read_the_file_through_llama_cpp_is_refused(tmp_path):
    path = fidelity(tmp_path / "f.json", quant_load="llama.cpp")
    with pytest.raises(CardRefused, match="did not read the quantised file as a GGUF"):
        cardresults._fidelity_block(path)


def test_a_llama_cpp_fidelity_that_read_the_file_as_a_gguf_is_refused(tmp_path):
    path = llama_fidelity(tmp_path / "f.json", quant_load="gguf")
    with pytest.raises(CardRefused, match=r"ran through llama.cpp but read the quantised file as 'gguf'"):
        cardresults._fidelity_block(path)


def test_a_top_k_on_the_transformers_route_is_refused(tmp_path):
    path = fidelity(tmp_path / "f.json", top_k=20, fidelity_basis="top_k", fidelity_label=ggufroute.fidelity_label(20))
    with pytest.raises(CardRefused, match=r"only the llama.cpp route reads top k"):
        cardresults._fidelity_block(path)


@pytest.mark.parametrize("top_k", [0, "20", True, -3])
def test_a_top_k_that_is_not_a_whole_number_of_at_least_one_is_refused(tmp_path, top_k):
    path = llama_fidelity(tmp_path / "f.json", top_k=20)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["top_k"] = top_k
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CardRefused, match="needs top_k as a whole number of at least 1"):
        cardresults._fidelity_block(path)


@pytest.mark.parametrize(("changes", "reason"), [
    ({"fidelity_basis": "top_k"}, "says its fidelity basis is 'top_k', but its top_k makes it 'full distribution'"),
    ({"fidelity_label": "a label the card would not state"}, "carries a fidelity label the card would not state"),
])
def test_a_fidelity_whose_basis_or_label_is_not_what_the_card_would_state_is_refused(tmp_path, changes, reason):
    path = llama_fidelity(tmp_path / "f.json", quant_load="llama.cpp", **changes)
    with pytest.raises(CardRefused, match=reason):
        cardresults._fidelity_block(path)


def test_a_top_k_fidelity_labelled_as_a_full_kl_is_refused(tmp_path):
    path = llama_fidelity(tmp_path / "f.json", top_k=20, fidelity_basis="top_k", fidelity_label=FULL_LABEL)
    with pytest.raises(CardRefused, match="carries a fidelity label the card would not state"):
        cardresults._fidelity_block(path)


def test_a_llama_cpp_fidelity_without_its_pinned_build_is_refused(tmp_path):
    path = llama_fidelity(tmp_path / "f.json", quant_load="llama.cpp", quant_runner=None)
    with pytest.raises(CardRefused, match=r"does not say which pinned llama.cpp build it ran"):
        cardresults._fidelity_block(path)


# ---------------------------------------------------------------- the document

def test_the_document_holds_every_measured_row_and_the_fidelity(tmp_path):
    document = cardresults.build_quant_results(full_folder(tmp_path), "Q4_K_M")
    assert document["quant"] == "Q4_K_M"
    assert set(document) == {"quant", "harmful", "harmless", "capability", "fidelity"}
    assert document["harmful"]["n"] == 1000 and document["capability"]["n"] == 1400


def test_the_document_states_the_route_and_build_of_each_figure(tmp_path):
    folder = full_folder(tmp_path)
    suite(folder / "mmluredux.json", 1100, 1400, provenance=LLAMA)
    llama_fidelity(folder / "fidelity.json", top_k=20, fidelity_basis="top_k",
                   fidelity_label=ggufroute.fidelity_label(20))
    document = cardresults.build_quant_results(folder, "Q4_K_M")
    assert document["harmful"]["route"] == "llama.cpp" and document["harmful"]["build"] == "b8123"
    assert document["capability"]["route"] == "llama.cpp" and document["capability"]["build"] == "b8123"
    assert document["fidelity"]["route"] == "llama.cpp" and document["fidelity"]["top_k"] == 20


def test_a_row_with_no_file_is_left_out_so_the_card_can_say_it_was_not_measured(tmp_path):
    folder = full_folder(tmp_path)
    (folder / "mmluredux.json").unlink()
    (folder / "fidelity.json").unlink()
    document = cardresults.build_quant_results(folder, "Q4_K_M")
    assert set(document) == {"quant", "harmful", "harmless"}


def test_only_the_measured_quantisation_can_be_recorded(tmp_path):
    with pytest.raises(CardRefused, match="the card measures Q4_K_M only, so Q5_K_M cannot be recorded here"):
        cardresults.build_quant_results(full_folder(tmp_path), "Q5_K_M")


def test_a_folder_with_no_measurement_files_is_refused_by_name(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    with pytest.raises(CardRefused, match="no measurement files for Q4_K_M were found"):
        cardresults.build_quant_results(folder, "Q4_K_M")


def test_a_refusal_row_from_transformers_refuses_the_whole_document(tmp_path):
    folder = full_folder(tmp_path)
    refusal(folder / "harmful.json", 0.0625, 1000, llama=False)
    with pytest.raises(CardRefused, match=r"was not generated through llama.cpp"):
        cardresults.build_quant_results(folder, "Q4_K_M")


# ---------------------------------------------------------------- the command

def test_the_command_writes_the_figures_and_says_so(tmp_path, capsys):
    out = tmp_path / "gguf-results.json"
    assert cardresults.quant_main(["--dir", str(full_folder(tmp_path)), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["quant"] == "Q4_K_M"
    assert f"wrote {out}" in capsys.readouterr().out


def test_the_command_refuses_with_the_reason_and_exit_two(tmp_path, capsys):
    folder = tmp_path / "empty"
    folder.mkdir()
    code = cardresults.quant_main(["--dir", str(folder), "--out", str(tmp_path / "x.json")])
    assert code == 2
    assert "card quant refused: no measurement files for Q4_K_M" in capsys.readouterr().err


def test_the_command_reports_a_path_it_cannot_write_to(tmp_path, capsys):
    code = cardresults.quant_main(["--dir", str(full_folder(tmp_path)), "--out", str(tmp_path)])
    assert code == 2
    assert "card quant not written" in capsys.readouterr().err


def test_the_fidelity_of_each_gguf_file_is_read_by_quantisation(tmp_path):
    specs = [
        f"Q4_K_M={fidelity(tmp_path / 'q4.json')}",
        f"Q8_0={llama_fidelity(tmp_path / 'q8.json', quant_load='llama.cpp')}",
    ]
    document = cardresults.fidelity_documents(specs)
    assert document["Q4_K_M"]["kld"] == 0.0123 and document["Q4_K_M"]["route"] == "transformers"
    assert document["Q8_0"]["build"] == "b8123"


@pytest.mark.parametrize(
    ("specs", "reason"), [(["Q4_K_M"], "needs QUANT=FILE"), (["Q4_K_M={f}", "Q4_K_M={f}"], "given twice")]
)
def test_a_bad_fidelity_spec_is_refused(tmp_path, specs, reason):
    path = fidelity(tmp_path / "f.json")
    with pytest.raises(CardRefused, match=reason):
        cardresults.fidelity_documents([spec.format(f=path) for spec in specs])
