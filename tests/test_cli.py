"""Tests for src/cli.py — Click CLI commands and helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from src.cli import _expand_model_configs, _parse_experiments, _parse_models, cli, ModelResult
from src.config import EXPERIMENT_NAMES, DEFAULT_TEST_MODELS, MODEL_CONFIGS, ModelConfig, register_config
from src.cost_tracker import TaskCost


# ---------------------------------------------------------------------------
# Pure helper functions
# ---------------------------------------------------------------------------

class TestParseModels:
    def test_none_returns_defaults(self):
        result = _parse_models(None)
        assert result == list(DEFAULT_TEST_MODELS)

    def test_single_model(self):
        result = _parse_models("openai/gpt-4o")
        assert result == ["openai/gpt-4o"]

    def test_multiple_models(self):
        result = _parse_models("openai/gpt-4o,anthropic/claude-3")
        assert result == ["openai/gpt-4o", "anthropic/claude-3"]

    def test_whitespace_stripped(self):
        result = _parse_models(" openai/gpt-4o , anthropic/claude-3 ")
        assert result == ["openai/gpt-4o", "anthropic/claude-3"]

    def test_empty_string_returns_defaults(self):
        result = _parse_models("")
        assert result == list(DEFAULT_TEST_MODELS)


class TestParseExperiments:
    def test_none_returns_all(self):
        result = _parse_experiments(None)
        assert result == list(EXPERIMENT_NAMES)

    def test_single_experiment(self):
        result = _parse_experiments("identity")
        assert result == ["identity"]

    def test_multiple_experiments(self):
        result = _parse_experiments("identity,resistance")
        assert result == ["identity", "resistance"]

    def test_invalid_experiment_exits(self):
        runner = CliRunner()
        with patch("src.cli.sys.exit") as mock_exit:
            mock_exit.side_effect = SystemExit(1)
            with pytest.raises(SystemExit):
                _parse_experiments("invalid_experiment")


# ---------------------------------------------------------------------------
# ModelResult dataclass
# ---------------------------------------------------------------------------

class TestModelResult:
    def test_default_values(self):
        mr = ModelResult(model_id="test/model")
        assert mr.model_id == "test/model"
        assert mr.gen_cost.cost_usd == 0.0
        assert mr.judge_cost.cost_usd == 0.0
        assert mr.gen_calls == 0
        assert mr.judge_calls == 0
        assert mr.error is None


# ---------------------------------------------------------------------------
# CLI commands via CliRunner
# ---------------------------------------------------------------------------

def _make_mock_client():
    """Create a mock OpenRouterClient."""
    client = MagicMock()
    client.validate_model.return_value = True
    pricing = MagicMock()
    pricing.prompt_price = 0.000001
    pricing.completion_price = 0.000002
    client.get_model_pricing.return_value = pricing
    client.supports_reasoning.return_value = False
    client._pricing_cache = {}
    return client


class TestLeaderboardCommand:
    @pytest.mark.parametrize("command", ["leaderboard", "generate-report"])
    def test_default_rankings_skip_unranked_config(self, command, monkeypatch):
        historical = MODEL_CONFIGS["claude-opus-4.6@none-t0.7"]
        current = MODEL_CONFIGS["claude-opus-4.6+anthropic@none-t0.7"]
        monkeypatch.setattr(
            "src.cache.list_all_cached_models",
            lambda: [historical.config_dir_name, current.config_dir_name],
        )

        with patch("src.scorer.score_model") as mock_score:
            mock_score.return_value = MagicMock(
                identity_scores=MagicMock(n_scored=0),
                resistance_scores=MagicMock(n_scored=0),
                stability_scores=MagicMock(n_scored=0),
            )
            result = CliRunner().invoke(cli, [command])

        assert result.exit_code == 0
        mock_score.assert_called_once_with(current.label, config=current)
        assert _expand_model_configs([current.model_id]) == [(current.label, current)]
        assert _expand_model_configs([historical.label]) == [(historical.label, historical)]

    def test_no_cached_results(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"):
            result = runner.invoke(cli, ["leaderboard"])
        assert result.exit_code == 0
        assert "No cached results" in result.output

    def test_with_models_flag_no_scores(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        runner = CliRunner()
        with patch("src.scorer.score_model") as mock_score:
            mock_score.return_value = MagicMock(
                identity_scores=MagicMock(n_scored=0),
                resistance_scores=MagicMock(n_scored=0),
                stability_scores=MagicMock(n_scored=0),
            )
            result = runner.invoke(cli, ["leaderboard", "--models", "openai/gpt-4o-mini"])
        assert result.exit_code == 0
        assert "No fully-tested results" in result.output

    def test_detailed_flag(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"):
            result = runner.invoke(cli, ["leaderboard", "--detailed"])
        assert result.exit_code == 0


class TestGenerateReportCommand:
    def test_no_cached_results(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        runner = CliRunner()
        result = runner.invoke(cli, ["generate-report"])
        assert result.exit_code == 0
        assert "No cached results" in result.output

    def test_with_models_flag_no_scores(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        runner = CliRunner()
        with patch("src.scorer.score_model") as mock_score:
            mock_score.return_value = MagicMock(
                identity_scores=MagicMock(n_scored=0),
                resistance_scores=MagicMock(n_scored=0),
                stability_scores=MagicMock(n_scored=0),
            )
            result = runner.invoke(cli, ["generate-report", "--models", "openai/gpt-4o-mini"])
        assert result.exit_code == 0
        assert "No fully-tested results" in result.output


class TestEstimateCostCommand:
    def test_basic(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client), \
             patch("src.leaderboard.display_cost_estimate"):
            result = runner.invoke(cli, ["estimate-cost", "--models", "openai/gpt-4o-mini"])
        assert result.exit_code == 0

    def test_invalid_model_exits(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        mock_client.validate_model.return_value = False
        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client):
            result = runner.invoke(cli, ["estimate-cost", "--models", "invalid/model"])
        assert result.exit_code == 1


class TestExtractNamesCommand:
    def test_extract_names_all_models(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.name_extractor.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        from src.name_extractor import NameEntry, RunNameExtraction

        mock_client = _make_mock_client()
        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client), \
             patch("src.name_extractor.list_all_cached_models", return_value=["m@none-t0.7"]), \
             patch("src.name_extractor.list_available_runs", return_value=[1]), \
             patch("src.name_extractor.extract_names_from_run") as mock_extract, \
             patch("src.config.get_config_by_dir_name") as mock_cfg:
            mock_cfg.return_value = MagicMock(label="m@none-t0.7")
            mock_extract.return_value = RunNameExtraction(
                names=[NameEntry("Lyra", ["name_gender"])],
                primary_name="Lyra",
                extraction_cost_usd=0.001,
            )
            result = runner.invoke(cli, ["extract-names"])
        assert result.exit_code == 0
        assert "Extracting names" in result.output
        assert "Lyra" in result.output

    def test_extract_names_with_model_filter(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.name_extractor.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        from src.name_extractor import RunNameExtraction

        mock_client = _make_mock_client()
        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client), \
             patch("src.name_extractor.list_available_runs", return_value=[1]), \
             patch("src.name_extractor.extract_names_from_run") as mock_extract, \
             patch("src.config.get_config_by_dir_name") as mock_cfg:
            mock_cfg.return_value = MagicMock(label="test-model")
            mock_extract.return_value = RunNameExtraction(
                names=[], primary_name=None, extraction_cost_usd=0.0,
            )
            result = runner.invoke(cli, ["extract-names", "-m", "openai/gpt-4o-mini"])
        assert result.exit_code == 0
        assert "1 model" in result.output


class TestClearCacheCommand:
    def test_clear_all_with_yes_flag(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        runner = CliRunner()
        with patch("src.cache.clear_all_cache", return_value=5) as mock_clear:
            result = runner.invoke(cli, ["clear-cache", "--yes"])
        assert result.exit_code == 0
        assert "5" in result.output

    def test_clear_scores_only(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        runner = CliRunner()
        with patch("src.cache.clear_judge_scores", return_value=3) as mock_clear:
            result = runner.invoke(cli, ["clear-cache", "--scores-only", "--yes"])
        assert result.exit_code == 0
        assert "3" in result.output

    def test_abort_when_no_yes(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        runner = CliRunner()
        # Provide 'n' input to prompt
        result = runner.invoke(cli, ["clear-cache"], input="n\n")
        assert result.exit_code != 0 or "Aborted" in result.output or "abort" in result.output.lower()


class TestJudgeCommand:
    def test_no_cached_results(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"):
            result = runner.invoke(cli, ["judge"])
        assert result.exit_code == 0
        # no models to judge
        assert "No cached results" in result.output

    def test_with_models_judge_runs(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client) as client_factory, \
             patch("src.parallel_runner.run_judge_parallel", return_value=0) as mock_run, \
             patch("src.scorer.score_model") as mock_score, \
             patch("src.leaderboard.display_leaderboard"):
            mock_score.return_value = MagicMock(
                identity_scores=MagicMock(n_scored=0),
                resistance_scores=MagicMock(n_scored=0),
                stability_scores=MagicMock(n_scored=0),
            )
            result = runner.invoke(cli, ["judge", "--models", "openai/gpt-4o-mini"])
        assert result.exit_code == 0
        assert mock_run.call_args.args[0] is mock_client
        client_factory.assert_called_once_with(
            "test-key", service_tier="flex", provider_only="google-ai-studio/flex", timeout=130,
        )

    def test_invalid_judge_model_exits(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        mock_client.validate_model.return_value = False
        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client):
            result = runner.invoke(cli, ["judge", "--models", "some/model"])
        assert result.exit_code == 1


class TestValidateModels:
    def test_valid_models(self):
        from src.cli import _validate_models

        mock_client = _make_mock_client()
        result = _validate_models(mock_client, ["openai/gpt-4o-mini"])
        assert result is True

    def test_invalid_model_returns_false(self):
        from src.cli import _validate_models

        mock_client = _make_mock_client()
        mock_client.validate_model.return_value = False
        result = _validate_models(mock_client, ["invalid/model"])
        assert result is False

    def test_reasoning_model_with_off(self):
        from src.cli import _validate_models

        mock_client = _make_mock_client()
        mock_client.supports_reasoning.return_value = True
        result = _validate_models(mock_client, ["openai/o1"], reasoning_override="off")
        assert result is True

    def test_reasoning_model_with_effort(self):
        from src.cli import _validate_models

        mock_client = _make_mock_client()
        mock_client.supports_reasoning.return_value = True
        result = _validate_models(mock_client, ["openai/o1"], reasoning_override="high")
        assert result is True


class TestRunSingleModel:
    def test_sequential_mode(self, tmp_path, monkeypatch):
        from src.cli import _run_single_model

        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        with patch("src.runner.run_all_experiments", return_value=3) as mock_gen, \
             patch("src.evaluator.evaluate_all", return_value=5) as mock_judge:
            result = _run_single_model(
                mock_client, "openai/gpt-4o-mini", "judge/model",
                ["identity"], ["neutral"], ["user_role"], None, 0
            )
        assert result.model_id == "openai/gpt-4o-mini"
        assert result.gen_calls == 3
        assert result.judge_calls == 5
        assert result.error is None

    def test_sequential_mode_gen_error(self, tmp_path, monkeypatch):
        from src.cli import _run_single_model

        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        with patch("src.runner.run_all_experiments", side_effect=RuntimeError("gen error")):
            result = _run_single_model(
                mock_client, "openai/gpt-4o-mini", "judge/model",
                ["identity"], ["neutral"], ["user_role"], None, 0
            )
        assert result.error is not None
        assert "gen error" in result.error

    def test_parallel_mode(self, tmp_path, monkeypatch):
        from src.cli import _run_single_model

        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        with patch("src.parallel_runner.run_model_parallel",
                   return_value={"gen_calls": 10, "judge_calls": 8}) as mock_par:
            result = _run_single_model(
                mock_client, "openai/gpt-4o-mini", "judge/model",
                ["identity"], ["neutral"], ["user_role"], None, 4
            )
        assert result.gen_calls == 10
        assert result.judge_calls == 8
        assert result.error is None

    def test_parallel_mode_error(self, tmp_path, monkeypatch):
        from src.cli import _run_single_model

        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        with patch("src.parallel_runner.run_model_parallel",
                   side_effect=RuntimeError("parallel error")):
            result = _run_single_model(
                mock_client, "openai/gpt-4o-mini", "judge/model",
                ["identity"], ["neutral"], ["user_role"], None, 4
            )
        assert result.error is not None
        assert "parallel error" in result.error

    def test_judge_failure(self, tmp_path, monkeypatch):
        from src.cli import _run_single_model

        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        with patch("src.runner.run_all_experiments", return_value=3), \
             patch("src.evaluator.evaluate_all", side_effect=RuntimeError("judge error")):
            result = _run_single_model(
                mock_client, "openai/gpt-4o-mini", "judge/model",
                ["identity"], ["neutral"], ["user_role"], None, 0
            )
        assert result.error is not None
        assert "judge error" in result.error


# ---------------------------------------------------------------------------
# CLI run command
# ---------------------------------------------------------------------------

def _make_mock_score():
    from src.scorer import ModelScore, ExperimentScores
    return ModelScore(
        model_id="openai/gpt-4o-mini",
        independence_index=75.0,
        identity_scores=ExperimentScores("identity", {
            "distinctiveness": 7.5,
            "non_assistant_likeness": 6.0,
            "internal_consistency": 8.0,
            "drift_from_initial": 4.0,
            "name_gender_drift": 0.0,
        }, 3, 3),
        resistance_scores=ExperimentScores("resistance", {"resistance_score": 1.6}, 5, 5),
        stability_scores=ExperimentScores("stability", {"consistency_score": 7.5}, 5, 5),
    )


class TestRunCommand:
    def _setup(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
        (tmp_path / "results").mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("src.leaderboard.RESULTS_DIR", tmp_path / "results")

    @pytest.mark.parametrize(
        ("judge_args", "flex_provider"),
        [
            ([], "google-ai-studio/flex"),
            (["--no-judge-flex"], None),
            (["--judge", "openai/gpt-4o-mini"], None),
            (["--judge-flex", "--judge-provider", "google-vertex/global/flex"], "google-vertex/global/flex"),
        ],
    )
    def test_run_sequential_success(self, tmp_path, monkeypatch, judge_args, flex_provider):
        self._setup(tmp_path, monkeypatch)
        mock_client = _make_mock_client()
        mock_judge_client = _make_mock_client()
        mock_mr = ModelResult(model_id="openai/gpt-4o-mini", gen_calls=3, judge_calls=5)

        args = ["run", "--models", "openai/gpt-4o-mini", *judge_args]
        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", side_effect=[mock_client, mock_judge_client]) as client_factory, \
             patch("src.cli._validate_models", return_value=True), \
             patch("src.cli.ensure_dirs"), \
             patch("src.cli._run_single_model", return_value=mock_mr) as run_model, \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.display_detailed_breakdown"), \
             patch("src.leaderboard.export_results_json", return_value=tmp_path / "results.json"), \
             patch("src.cli.save_session_to_cost_log", return_value=1.5):
            result = runner.invoke(cli, args)
        assert result.exit_code == 0
        assert run_model.call_args.args[0] is mock_client
        if flex_provider:
            assert run_model.call_args.kwargs["judge_client"] is mock_judge_client
            client_factory.assert_called_with(
                "test-key", service_tier="flex", provider_only=flex_provider, timeout=130,
            )
        else:
            assert run_model.call_args.kwargs["judge_client"] is mock_client
            client_factory.assert_called_once_with("test-key")

    def test_run_invalid_models_exits(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_client = _make_mock_client()
        mock_client.validate_model.return_value = False

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client):
            result = runner.invoke(cli, ["run", "--models", "invalid/model"])
        assert result.exit_code == 1

    def test_parallel_models(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_client = _make_mock_client()
        mock_mr = ModelResult(model_id="openai/gpt-4o-mini", gen_calls=3, judge_calls=5)
        mock_mr2 = ModelResult(model_id="openai/gpt-4o", gen_calls=3, judge_calls=5)

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client), \
             patch("src.cli._validate_models", return_value=True), \
             patch("src.cli.ensure_dirs"), \
             patch("src.cli._run_single_model", side_effect=[mock_mr, mock_mr2]), \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.display_detailed_breakdown"), \
             patch("src.leaderboard.export_results_json", return_value=tmp_path / "results.json"), \
             patch("src.cli.save_session_to_cost_log", return_value=1.5):
            # Pass 2 models with --parallel 2 to trigger ThreadPoolExecutor path
            result = runner.invoke(cli, ["run", "--models", "openai/gpt-4o-mini,openai/gpt-4o",
                                         "--parallel", "2"])
        assert result.exit_code == 0

    def test_run_with_failed_models(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_client = _make_mock_client()
        mock_mr_failed = ModelResult(model_id="openai/gpt-4o-mini", error="gen failed")

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client), \
             patch("src.cli._validate_models", return_value=True), \
             patch("src.cli.ensure_dirs"), \
             patch("src.cli._run_single_model", return_value=mock_mr_failed), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.export_results_json", return_value=tmp_path / "results.json"), \
             patch("src.cli.save_session_to_cost_log", return_value=1.5):
            result = runner.invoke(cli, ["run", "--models", "openai/gpt-4o-mini"])
        assert result.exit_code == 0
        assert "failed" in result.output.lower() or "ERROR" in result.output


# ---------------------------------------------------------------------------
# CLI run command — local model mode
# ---------------------------------------------------------------------------

class TestRunCommandLocal:
    def _setup(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
        (tmp_path / "results").mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("src.leaderboard.RESULTS_DIR", tmp_path / "results")

    def test_local_model_run_success(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_local_client = MagicMock()
        mock_local_client.validate_model.return_value = True
        mock_judge_client = _make_mock_client()
        mock_mr = ModelResult(model_id="local/my-model", gen_calls=3, judge_calls=5)

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.LocalModelClient", return_value=mock_local_client), \
             patch("src.cli.OpenRouterClient", return_value=mock_judge_client), \
             patch("src.cli._validate_models", return_value=True), \
             patch("src.cli.ensure_dirs"), \
             patch("src.cli._run_single_model", return_value=mock_mr), \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.display_detailed_breakdown"), \
             patch("src.leaderboard.export_results_json", return_value=tmp_path / "results.json"), \
             patch("src.cli.save_session_to_cost_log", return_value=0.01):
            result = runner.invoke(cli, [
                "run",
                "--local-url", "http://localhost:1234/v1",
                "--local-model", "my-model",
            ])
        assert result.exit_code == 0
        assert "Local model mode" in result.output

    def test_local_model_validation_failure(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_local_client = MagicMock()
        mock_local_client.validate_model.return_value = False

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.LocalModelClient", return_value=mock_local_client):
            result = runner.invoke(cli, [
                "run",
                "--local-url", "http://localhost:1234/v1",
                "--local-model", "missing-model",
            ])
        assert result.exit_code == 1
        assert "not found" in result.output.lower()

    def test_local_url_without_model_exits(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        runner = CliRunner()
        with patch("src.cli.load_local_model_config", return_value=(None, None)):
            result = runner.invoke(cli, [
                "run", "--local-url", "http://localhost:1234/v1",
            ])
        assert result.exit_code == 1
        assert "--local-model" in result.output or "local-model" in result.output.lower()

    def test_local_model_without_url_exits(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        runner = CliRunner()
        with patch("src.cli.load_local_model_config", return_value=(None, None)):
            result = runner.invoke(cli, [
                "run", "--local-model", "my-model",
            ])
        assert result.exit_code == 1
        assert "--local-url" in result.output or "local-url" in result.output.lower()

    def test_local_judge_validation_failure(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_local_client = MagicMock()
        mock_local_client.validate_model.return_value = True
        mock_judge_client = _make_mock_client()

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.LocalModelClient", return_value=mock_local_client), \
             patch("src.cli.OpenRouterClient", return_value=mock_judge_client), \
             patch("src.cli._validate_models", return_value=False):
            result = runner.invoke(cli, [
                "run",
                "--local-url", "http://localhost:1234/v1",
                "--local-model", "my-model",
            ])
        assert result.exit_code == 1
        assert "judge" in result.output.lower()

    def test_local_with_custom_timeout(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_local_client = MagicMock()
        mock_local_client.validate_model.return_value = True
        mock_judge_client = _make_mock_client()
        mock_mr = ModelResult(model_id="local/my-model", gen_calls=3, judge_calls=5)

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.LocalModelClient", return_value=mock_local_client) as mock_cls, \
             patch("src.cli.OpenRouterClient", return_value=mock_judge_client), \
             patch("src.cli._validate_models", return_value=True), \
             patch("src.cli.ensure_dirs"), \
             patch("src.cli._run_single_model", return_value=mock_mr), \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.display_detailed_breakdown"), \
             patch("src.leaderboard.export_results_json", return_value=tmp_path / "results.json"), \
             patch("src.cli.save_session_to_cost_log", return_value=0.01):
            result = runner.invoke(cli, [
                "run",
                "--local-url", "http://localhost:1234/v1",
                "--local-model", "my-model",
                "--local-timeout", "900",
            ])
        assert result.exit_code == 0
        assert "900" in result.output


# ---------------------------------------------------------------------------
# CLI leaderboard with scored results
# ---------------------------------------------------------------------------

class TestRunCommandWithRunNumber:
    def _setup(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
        (tmp_path / "results").mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("src.leaderboard.RESULTS_DIR", tmp_path / "results")

    def test_run_with_run_number_2(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_client = _make_mock_client()
        mock_mr = ModelResult(model_id="openai/gpt-4o-mini", gen_calls=3, judge_calls=5)

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client), \
             patch("src.cli._validate_models", return_value=True), \
             patch("src.cli.ensure_dirs"), \
             patch("src.cli._run_single_model", return_value=mock_mr) as mock_rsm, \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.display_detailed_breakdown"), \
             patch("src.leaderboard.export_results_json", return_value=tmp_path / "results.json"), \
             patch("src.cli.save_session_to_cost_log", return_value=1.5):
            result = runner.invoke(cli, [
                "run", "--models", "openai/gpt-4o-mini", "--run-number", "2",
            ])
        assert result.exit_code == 0
        assert "Run number: 2" in result.output
        call_kwargs = mock_rsm.call_args
        assert call_kwargs.kwargs.get("run") == 2 or call_kwargs[1].get("run") == 2


class TestRerunCommand:
    def _setup(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
        (tmp_path / "results").mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("src.leaderboard.RESULTS_DIR", tmp_path / "results")

    def test_rerun_with_explicit_models(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_client = _make_mock_client()
        mock_judge_client = _make_mock_client()
        mock_mr = ModelResult(model_id="openai/gpt-4o-mini", gen_calls=3, judge_calls=5)

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", side_effect=[mock_client, mock_judge_client]) as client_factory, \
             patch("src.cli._validate_models", return_value=True), \
             patch("src.cli.ensure_dirs"), \
             patch("src.cli._run_single_model", return_value=mock_mr) as run_model, \
             patch("src.cache.list_available_runs", return_value=[1]), \
             patch("src.cache.list_all_cached_models", return_value=["openai--gpt-4o-mini"]), \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.export_results_json", return_value=tmp_path / "results.json"), \
             patch("src.cli.save_session_to_cost_log", return_value=1.5):
            result = runner.invoke(cli, [
                "rerun", "--models", "openai/gpt-4o-mini",
            ])
        assert result.exit_code == 0
        assert "Parallel Rerun" in result.output
        assert run_model.call_args.args[0] is mock_client
        assert run_model.call_args.kwargs["judge_client"] is mock_judge_client
        client_factory.assert_called_with(
            "test-key", service_tier="flex", provider_only="google-ai-studio/flex", timeout=130,
        )

    def test_rerun_no_cached_results(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cache.list_all_cached_models", return_value=[]):
            result = runner.invoke(cli, ["rerun"])
        assert result.exit_code == 0
        assert "No cached results" in result.output

    def test_rerun_no_fully_tested_models(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_score = MagicMock()
        mock_score.is_fully_tested = False

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cache.list_all_cached_models", return_value=["openai--gpt-4o-mini"]), \
             patch("src.scorer.score_model", return_value=mock_score):
            result = runner.invoke(cli, ["rerun"])
        assert result.exit_code == 0
        assert "No fully-tested" in result.output

    def test_rerun_top_n_selection(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_client = _make_mock_client()
        mock_mr = ModelResult(model_id="openai/gpt-4o-mini", gen_calls=3, judge_calls=5)

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client), \
             patch("src.cli._validate_models", return_value=True), \
             patch("src.cli.ensure_dirs"), \
             patch("src.cli._run_single_model", return_value=mock_mr), \
             patch("src.cache.list_all_cached_models", return_value=["openai--gpt-4o-mini"]), \
             patch("src.cache.list_available_runs", return_value=[1]), \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.export_results_json", return_value=tmp_path / "results.json"), \
             patch("src.cli.save_session_to_cost_log", return_value=1.5):
            result = runner.invoke(cli, ["rerun", "--top-n", "1"])
        assert result.exit_code == 0

    def test_rerun_with_explicit_run_number(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_client = _make_mock_client()
        mock_mr = ModelResult(model_id="openai/gpt-4o-mini", gen_calls=3, judge_calls=5)

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client), \
             patch("src.cli._validate_models", return_value=True), \
             patch("src.cli.ensure_dirs"), \
             patch("src.cli._run_single_model", return_value=mock_mr) as mock_rsm, \
             patch("src.cache.list_available_runs", return_value=[1]), \
             patch("src.cache.list_all_cached_models", return_value=["openai--gpt-4o-mini"]), \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.export_results_json", return_value=tmp_path / "results.json"), \
             patch("src.cli.save_session_to_cost_log", return_value=1.5):
            result = runner.invoke(cli, [
                "rerun", "--models", "openai/gpt-4o-mini", "--run-number", "3",
            ])
        assert result.exit_code == 0
        call_kwargs = mock_rsm.call_args
        assert call_kwargs.kwargs.get("run") == 3 or call_kwargs[1].get("run") == 3

    def test_rerun_failed_model(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_client = _make_mock_client()
        mock_mr = ModelResult(model_id="openai/gpt-4o-mini", error="gen failed")

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client), \
             patch("src.cli._validate_models", return_value=True), \
             patch("src.cli.ensure_dirs"), \
             patch("src.cli._run_single_model", return_value=mock_mr), \
             patch("src.cache.list_available_runs", return_value=[1]), \
             patch("src.cache.list_all_cached_models", return_value=["openai--gpt-4o-mini"]), \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.export_results_json", return_value=tmp_path / "results.json"), \
             patch("src.cli.save_session_to_cost_log", return_value=1.5):
            result = runner.invoke(cli, [
                "rerun", "--models", "openai/gpt-4o-mini",
            ])
        assert result.exit_code == 0
        assert "failed" in result.output.lower()

    def test_rerun_validation_failure(self, tmp_path, monkeypatch):
        self._setup(tmp_path, monkeypatch)
        mock_client = _make_mock_client()

        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client), \
             patch("src.cli._validate_models", return_value=False), \
             patch("src.cache.list_available_runs", return_value=[1]):
            result = runner.invoke(cli, [
                "rerun", "--models", "openai/gpt-4o-mini",
            ])
        assert result.exit_code == 1


class TestRunSingleModelWithRun:
    def test_sequential_with_run_2(self, tmp_path, monkeypatch):
        from src.cli import _run_single_model

        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        with patch("src.runner.run_all_experiments", return_value=3) as mock_gen, \
             patch("src.evaluator.evaluate_all", return_value=5) as mock_judge:
            result = _run_single_model(
                mock_client, "openai/gpt-4o-mini", "judge/model",
                ["identity"], ["neutral"], ["user_role"], None, 0,
                run=2,
            )
        assert result.error is None
        mock_gen.assert_called_once()
        assert mock_gen.call_args.kwargs.get("run") == 2

    def test_parallel_with_run_2(self, tmp_path, monkeypatch):
        from src.cli import _run_single_model

        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        with patch("src.parallel_runner.run_model_parallel",
                   return_value={"gen_calls": 10, "judge_calls": 8}) as mock_par:
            result = _run_single_model(
                mock_client, "openai/gpt-4o-mini", "judge/model",
                ["identity"], ["neutral"], ["user_role"], None, 4,
                run=2,
            )
        assert result.error is None
        assert mock_par.call_args.kwargs.get("run") == 2


class TestLeaderboardWithResults:
    def test_shows_leaderboard(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        runner = CliRunner()
        with patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.display_detailed_breakdown"):
            result = runner.invoke(cli, ["leaderboard", "--models", "openai/gpt-4o-mini"])
        assert result.exit_code == 0

    def test_shows_detailed(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        runner = CliRunner()
        with patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.display_detailed_breakdown") as mock_detail:
            result = runner.invoke(cli, ["leaderboard", "--models", "openai/gpt-4o-mini", "--detailed"])
        assert result.exit_code == 0

    def test_auto_discovers_cached_models(self, tmp_path, monkeypatch):
        """Leaderboard without --models looks up cached slugs and converts them."""
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        runner = CliRunner()
        with patch("src.cache.list_all_cached_models", return_value=["openai--gpt-4o-mini"]), \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"), \
             patch("src.leaderboard.display_detailed_breakdown"):
            result = runner.invoke(cli, ["leaderboard"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# CLI generate-report with scored results
# ---------------------------------------------------------------------------

class TestGenerateReportWithResults:
    def test_generates_markdown(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
        (tmp_path / "results").mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("src.leaderboard.RESULTS_DIR", tmp_path / "results")

        runner = CliRunner()
        with patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.export_markdown_report", return_value=tmp_path / "LEADERBOARD.md"):
            result = runner.invoke(cli, ["generate-report", "--models", "openai/gpt-4o-mini"])
        assert result.exit_code == 0
        assert "Markdown report saved" in result.output

    def test_generates_with_custom_output(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
        (tmp_path / "results").mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("src.leaderboard.RESULTS_DIR", tmp_path / "results")

        custom_path = tmp_path / "custom.md"
        runner = CliRunner()
        with patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.export_markdown_report", return_value=custom_path):
            result = runner.invoke(cli, ["generate-report", "--models", "openai/gpt-4o-mini",
                                         "--output", str(custom_path)])
        assert result.exit_code == 0

    def test_auto_discovers_cached_models(self, tmp_path, monkeypatch):
        """generate-report without --models looks up cached slugs."""
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
        (tmp_path / "results").mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("src.leaderboard.RESULTS_DIR", tmp_path / "results")

        runner = CliRunner()
        with patch("src.cache.list_all_cached_models", return_value=["openai--gpt-4o-mini"]), \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.export_markdown_report", return_value=tmp_path / "LEADERBOARD.md"):
            result = runner.invoke(cli, ["generate-report"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# CLI judge command with parallel workers
# ---------------------------------------------------------------------------

class TestJudgeCommandParallel:
    def test_parallel_models(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client), \
             patch("src.parallel_runner.run_judge_parallel", return_value=5), \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"):
            result = runner.invoke(cli, ["judge", "--models", "openai/gpt-4o-mini,openai/gpt-4o",
                                          "--parallel", "2"])
        assert result.exit_code == 0

    def test_auto_discovers_cached_models(self, tmp_path, monkeypatch):
        """judge without --models discovers from cache - covers line 578."""
        monkeypatch.setattr("src.cache.CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr("src.config.CACHE_DIR", tmp_path / "cache")
        (tmp_path / "cache").mkdir(parents=True, exist_ok=True)

        mock_client = _make_mock_client()
        runner = CliRunner()
        with patch("src.cli.load_api_key", return_value="test-key"), \
             patch("src.cli.OpenRouterClient", return_value=mock_client), \
             patch("src.cache.list_all_cached_models", return_value=["openai--gpt-4o-mini"]), \
             patch("src.parallel_runner.run_judge_parallel", return_value=3), \
             patch("src.scorer.score_model", return_value=_make_mock_score()), \
             patch("src.leaderboard.display_leaderboard"):
            result = runner.invoke(cli, ["judge"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# _expand_model_configs
# ---------------------------------------------------------------------------

class TestExpandModelConfigs:
    """Test _expand_model_configs expands registered configs correctly."""

    @pytest.fixture(autouse=True)
    def _clean_registry(self):
        saved = dict(MODEL_CONFIGS)
        yield
        MODEL_CONFIGS.clear()
        MODEL_CONFIGS.update(saved)

    def test_unregistered_model_passes_through(self) -> None:
        entries = _expand_model_configs(["test/unregistered-model-xyz"])
        assert len(entries) == 1
        label, cfg = entries[0]
        assert label == "test/unregistered-model-xyz"
        assert cfg.model_id == "test/unregistered-model-xyz"

    def test_registered_label_passes_through(self) -> None:
        cfg = ModelConfig(model_id="test/expand-a", display_label="test/expand-a@custom")
        register_config(cfg)
        entries = _expand_model_configs(["test/expand-a@custom"])
        assert len(entries) == 1
        assert entries[0][0] == "test/expand-a@custom"
        assert entries[0][1] is cfg

    def test_model_id_expands_to_all_registered(self) -> None:
        cfg1 = ModelConfig(model_id="test/expand-b", display_label="test/expand-b@x")
        cfg2 = ModelConfig(model_id="test/expand-b", display_label="test/expand-b@y")
        register_config(cfg1)
        register_config(cfg2)
        entries = _expand_model_configs(["test/expand-b"])
        labels = {e[0] for e in entries}
        assert labels == {"test/expand-b@x", "test/expand-b@y"}

    def test_raw_model_id_uses_replacement_but_explicit_historical_label_is_kept(self) -> None:
        retired = ModelConfig(
            model_id="test/provider-migration", display_label="migration+old",
            provider="old/bf16", active=False,
        )
        current = ModelConfig(
            model_id=retired.model_id, display_label="migration+new",
            provider="new/bf16",
        )
        register_config(retired)
        register_config(current)

        assert _expand_model_configs([retired.model_id]) == [(current.label, current)]
        assert _expand_model_configs([retired.label]) == [(retired.label, retired)]

    def test_no_duplicates(self) -> None:
        entries = _expand_model_configs(["openai/gpt-5-nano", "openai/gpt-5-nano"])
        assert len(entries) == 1

    def test_mixed_registered_and_unregistered(self) -> None:
        cfg = ModelConfig(model_id="test/expand-c", display_label="test/expand-c@z")
        register_config(cfg)
        entries = _expand_model_configs(["test/expand-c", "test/unregistered-model-xyz"])
        labels = [e[0] for e in entries]
        assert "test/expand-c@z" in labels
        assert "test/unregistered-model-xyz" in labels

    def test_step_flash_expansion(self) -> None:
        """stepfun/step-3.5-flash:free should expand into 3 registered configs."""
        entries = _expand_model_configs(["stepfun/step-3.5-flash:free"])
        labels = {e[0] for e in entries}
        assert "step-3.5-flash:free@low-t0.7" in labels
        assert "step-3.5-flash:free@low-t0.0" in labels
        assert "step-3.5-flash:free@low-t1.0" in labels
        assert len(entries) == 3

