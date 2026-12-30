"""Setting only a key's account picks a login. It never changes which MCP servers the key reaches."""

import os
import uuid
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final

import psycopg
import pytest
from integration._support.auth_accounts import (
    LICENSED,
    Cluster,
    Tickets,
    account_cluster,
    bearer,
    key_holder,
    permission_of,
    tickets_server,
    use_cluster_database,
)
from integration._support.client import Gateway, Scenario, eventually, object_value, string_value
from integration._support.mcp import McpCaller, mcp_peer, tool_calls
from pydantic import JsonValue, TypeAdapter

_HEADERS: Final = TypeAdapter(dict[bytes, bytes])
_DEFAULT: Final = "Bearer default-bearer"
_REFUSED: Final = None


@pytest.fixture(scope="module")
def cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    sections: Final = {"general_settings": {"user_url_allowed_hosts": ["127.0.0.1"]}}
    with account_cluster(tmp_path_factory.mktemp("account-reach"), sections=sections) as value:
        yield value


@pytest.fixture
def pod(cluster: Cluster, monkeypatch: pytest.MonkeyPatch) -> Gateway:
    use_cluster_database(cluster, monkeypatch)
    return cluster.pod


@pytest.fixture
def scenario(pod: Gateway) -> Iterator[Scenario]:
    with pod.scenario() as value:
        yield value


@dataclass(frozen=True, slots=True)
class Fleet:
    """Three servers a team grants and one it doesn't, each with a default login and two accounts."""

    github: Tickets
    slack: Tickets
    linear: Tickets
    jira: Tickets
    team: str

    def servers(self) -> tuple[Tickets, ...]:
        return self.github, self.slack, self.linear, self.jira

    def granted(self, *servers: Tickets) -> dict[str, JsonValue]:
        return {"mcp_servers": [one.server for one in servers]}

    def reach(self, pod: Gateway, key: str) -> tuple[Mapping[str, tuple[str | None, str | None]], tuple[object, ...]]:
        """The login each server is called with over REST and /mcp, and what each of the two lists."""
        rest: Final = McpCaller(pod, key, "rest")
        rpc: Final = McpCaller(pod, key, "mcp")

        def login(server: Tickets) -> str | None:
            calls: Final = tool_calls(server.peer.drain())
            if not calls:
                return _REFUSED
            return _HEADERS.validate_python(calls[0]["headers"])[b"authorization"].decode()

        def both(server: Tickets) -> tuple[str | None, str | None]:
            server.peer.drain()
            rest.call("add", {"a": 2, "b": 3}, server_id=server.server)
            over_rest: Final = login(server)
            rpc.call(f"{server.alias}-add", {"a": 2, "b": 3})
            return over_rest, login(server)

        logins: Final = {one.server: both(one) for one in self.servers()}
        return logins, tuple(tuple(sorted(caller.list_tools().tools)) for caller in (rest, rpc))


@contextmanager
def _fleet(scenario: Scenario) -> Iterator[Fleet]:
    with (
        tickets_server(scenario, "read-only", "ops") as github,
        tickets_server(scenario, "read-only") as slack,
        tickets_server(scenario, "read-only") as linear,
        tickets_server(scenario, "read-only") as jira,
    ):
        granted: Final[list[JsonValue]] = [github.server, slack.server, linear.server]
        yield Fleet(github, slack, linear, jira, scenario.team(object_permission={"mcp_servers": granted}))


@pytest.fixture
def fleet(scenario: Scenario) -> Iterator[Fleet]:
    with _fleet(scenario) as value:
        yield value


def _ok(pod: Gateway, path: str, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    response: Final = pod.request("POST", path, body)
    assert response.status_code == 200, f"{path}: {response.text}"
    return object_value(response.json())


def _set(pod: Gateway, path: str, key: str, fields: Mapping[str, JsonValue], grants: Mapping[str, JsonValue]) -> str:
    """Send only the account map. ``fields`` are what the key was generated with. Returns the key to use now."""
    permission: Final[dict[str, JsonValue]] = {"mcp_auth_profiles": dict(grants)}
    match path:
        case "update":
            _ok(pod, "/key/update", {"key": key, "object_permission": permission})
        case "bulk":
            answer: Final = _ok(pod, "/key/bulk_update", {"keys": [{"key": key, "object_permission": permission}]})
            assert answer["failed_updates"] == [], answer
        case "regenerate":
            return string_value(_ok(pod, "/key/regenerate", {"key": key, "object_permission": permission})["key"])
        case _:
            own: Final = fields.get("object_permission")
            merged: Final[dict[str, JsonValue]] = {**(object_value(own) if own else {}), **permission}
            return string_value(_ok(pod, "/key/generate", {**fields, "object_permission": merged})["key"])
    return key


def _with(logins: Mapping[str, tuple[str | None, str | None]], server: Tickets, account: str) -> Mapping[str, object]:
    before: Final = logins[server.server]
    return {**logins, server.server: tuple(None if one is None else f"Bearer {account}-token" for one in before)}


@pytest.mark.parametrize("path", ("update", "bulk", pytest.param("regenerate", marks=LICENSED), "generate"))
@pytest.mark.parametrize("own", ({}, {"object_permission": {"mcp_servers": []}}), ids=("no-row", "empty-list"))
def test_a_team_key_takes_an_account_and_keeps_its_team_servers(
    pod: Gateway, scenario: Scenario, fleet: Fleet, path: str, own: Mapping[str, JsonValue]
) -> None:
    fields: Final[dict[str, JsonValue]] = {"team_id": fleet.team, **own}
    # Regenerate retires this key, so its cleanup accepts a 404.
    key: Final = string_value(_ok(pod, "/key/generate", fields)["key"])
    scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [key]})
    logins, listed = fleet.reach(pod, key)
    assert [logins[one.server] for one in fleet.servers()] == [(_DEFAULT, _DEFAULT)] * 3 + [(_REFUSED, _REFUSED)]

    now: Final = _set(pod, path, key, fields, {fleet.github.server: "read-only"})
    if now != key:
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [now]})

    assert fleet.reach(pod, now) == (_with(logins, fleet.github, "read-only"), listed)


_KINDS: Final = ("team-member", "no-mcp-servers", "all-proxy", "own-list")


def _fields(pod: Gateway, scenario: Scenario, fleet: Fleet, kind: str) -> dict[str, JsonValue]:
    two: Final = fleet.granted(fleet.github, fleet.slack)
    match kind:
        case "user-grants":
            return {"user_id": scenario.user(object_permission=two)}
        case "team-member":
            return {"user_id": scenario.member(fleet.team), "team_id": fleet.team}
        case "organization":
            return {"organization_id": scenario.organization(object_permission=two)}
        case "access-group":
            name: Final = f"reach-{uuid.uuid4().hex[:8]}"
            made: Final = pod.request(
                "POST", "/v1/access_group", {"access_group_name": name, "access_mcp_server_ids": two["mcp_servers"]}
            )
            assert made.status_code == 201, made.text
            identity: Final = string_value(object_value(made.json())["access_group_id"])
            scenario.cleanups.callback(pod.request, "DELETE", f"/v1/access_group/{identity}")
            return {"access_group_ids": [identity]}
        case "no-mcp-servers":
            return {"team_id": fleet.team, "object_permission": {"mcp_servers": ["no-mcp-servers"]}}
        case "all-proxy":
            return {"team_id": fleet.team, "object_permission": {"mcp_servers": ["all-proxy-mcpservers"]}}
        case "own-list":
            return {"team_id": fleet.team, "object_permission": two}
        case _:
            return {}


@pytest.mark.parametrize("kind", _KINDS)
def test_setting_only_an_account_never_changes_reach(pod: Gateway, scenario: Scenario, fleet: Fleet, kind: str) -> None:
    fields: Final = _fields(pod, scenario, fleet, kind)
    key: Final = scenario.key(**fields)
    logins, listed = fleet.reach(pod, key)
    before: Final = permission_of(key_holder(key))

    _set(pod, "update", key, fields, {fleet.github.server: "read-only"})

    assert fleet.reach(pod, key) == (_with(logins, fleet.github, "read-only"), listed)
    after: Final = permission_of(key_holder(key))
    assert after is not None
    assert (after["mcp_servers"] or []) == ((before or {}).get("mcp_servers") or [])


def test_an_account_never_opens_a_server(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    key: Final = scenario.key(team_id=fleet.team)
    logins, listed = fleet.reach(pod, key)
    grants: Final[dict[str, JsonValue]] = {fleet.jira.server: "read-only"}

    _set(pod, "update", key, {}, grants)

    assert fleet.reach(pod, key) == (logins, listed)
    refused: Final = pod.request(
        "POST", "/key/generate", {"team_id": fleet.team, "object_permission": {"mcp_auth_profiles": grants}}
    )
    assert refused.status_code == 400, refused.text


def test_change_and_clear_take_one_request(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    key: Final = scenario.key(team_id=fleet.team)
    logins, listed = fleet.reach(pod, key)
    _set(pod, "update", key, {}, {fleet.github.server: "read-only"})

    _set(pod, "update", key, {}, {fleet.github.server: "ops"})
    assert fleet.reach(pod, key) == (_with(logins, fleet.github, "ops"), listed)

    _set(pod, "update", key, {}, {})
    assert fleet.reach(pod, key) == (logins, listed)


def _refused(pod: Gateway, path: str, key: str, grants: Mapping[str, JsonValue]) -> None:
    permission: Final[dict[str, JsonValue]] = {"mcp_auth_profiles": dict(grants)}
    if path == "bulk":
        answer: Final = _ok(pod, "/key/bulk_update", {"keys": [{"key": key, "object_permission": permission}]})
        assert not answer["successful_updates"], answer
        assert "has no MCP server list of its own" in str(answer["failed_updates"]), answer
        return
    response: Final = pod.request("POST", f"/key/{path}", {"key": key, "object_permission": permission})
    assert response.status_code == 400, response.text
    assert "has no MCP server list of its own" in response.text


def _submitter(pod: Gateway, scenario: Scenario, fleet: Fleet) -> str:
    """A team member who registered a server that an admin then approved."""
    user: Final = scenario.member(fleet.team)
    key: Final = scenario.key(team_id=fleet.team, user_id=user)
    peers: Final = mcp_peer()
    peer: Final = peers.__enter__()
    scenario.cleanups.callback(peers.__exit__, None, None, None)
    alias: Final = "submitted" + uuid.uuid4().hex[:8]
    body: Final = {"server_name": alias, "alias": alias, **object_value(peer.registration())}
    made: Final = pod.client.post("/v1/mcp/server/register", json=body, headers={"x-litellm-api-key": key})
    assert made.status_code == 201, made.text
    server: Final = string_value(object_value(made.json())["server_id"])
    scenario.cleanups.callback(pod.request, "DELETE", f"/v1/mcp/server/{server}")
    approved: Final = pod.request("PUT", f"/v1/mcp/server/{server}/approve")
    assert approved.status_code == 200, approved.text
    return user


def _at_risk(pod: Gateway, scenario: Scenario, fleet: Fleet, kind: str) -> str:
    """A key without a permission row that an empty server list would narrow."""
    match kind:
        case "admin-owner":
            return scenario.key(user_id=scenario.user(user_role="proxy_admin"))
        case "member-without-team":
            return scenario.key(user_id=scenario.member(fleet.team))
        case "submitter":
            return scenario.key(user_id=_submitter(pod, scenario, fleet))
        case "submitter-in-team":
            return scenario.key(user_id=_submitter(pod, scenario, fleet), team_id=fleet.team)
        case _:
            return scenario.key(**_fields(pod, scenario, fleet, kind))


def _listed(pod: Gateway, key: str) -> tuple[object, ...]:
    return tuple(tuple(sorted(McpCaller(pod, key, one).list_tools().tools)) for one in ("rest", "mcp"))


@pytest.mark.parametrize("path", ("update", "bulk", pytest.param("regenerate", marks=LICENSED), "clear"))
@pytest.mark.parametrize(
    "kind",
    (
        "no-team",
        "user-grants",
        "organization",
        "access-group",
        "member-without-team",
        "admin-owner",
        "submitter",
        "submitter-in-team",
    ),
)
def test_an_account_alone_is_refused_where_an_empty_list_would_narrow(
    pod: Gateway, scenario: Scenario, fleet: Fleet, kind: str, path: str
) -> None:
    key: Final = _at_risk(pod, scenario, fleet, kind)
    logins, listed = fleet.reach(pod, key)
    names: Final = _listed(pod, key)
    grants: Final[dict[str, JsonValue]] = {} if path == "clear" else {fleet.github.server: "read-only"}

    _refused(pod, "update" if path == "clear" else path, key, grants)

    assert permission_of(key_holder(key)) is None
    assert (fleet.reach(pod, key), _listed(pod, key)) == ((logins, listed), names)


def test_naming_the_servers_takes_the_account(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    key: Final = scenario.key()
    servers: Final = fleet.granted(fleet.github, fleet.slack)

    _ok(
        pod,
        "/key/update",
        {"key": key, "object_permission": {**servers, "mcp_auth_profiles": {fleet.github.server: "ops"}}},
    )

    assert fleet.github.credential(pod, key) == bearer("ops-token")


def test_bulk_update_refuses_only_the_key_without_a_list(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    open_key: Final = scenario.key()
    team_key: Final = scenario.key(team_id=fleet.team)
    permission: Final[dict[str, JsonValue]] = {"mcp_auth_profiles": {fleet.github.server: "read-only"}}

    answer: Final = _ok(
        pod,
        "/key/bulk_update",
        {"keys": [{"key": one, "object_permission": permission} for one in (open_key, team_key)]},
    )

    assert [
        len(TypeAdapter(list[object]).validate_python(answer[name]))
        for name in ("successful_updates", "failed_updates")
    ] == [1, 1]
    assert permission_of(key_holder(open_key)) is None
    assert fleet.github.credential(pod, team_key) == bearer("read-only-token")


@pytest.mark.parametrize("kind", ("no-team", "admin-owner"))
def test_a_key_saved_with_no_servers_stays_restricted(
    pod: Gateway, scenario: Scenario, fleet: Fleet, kind: str
) -> None:
    fields: Final[dict[str, JsonValue]] = {"object_permission": {"mcp_servers": []}}
    if kind == "admin-owner":
        fields["user_id"] = scenario.user(user_role="proxy_admin")
    key: Final = scenario.key(**fields)
    before: Final = fleet.reach(pod, key), _listed(pod, key)

    _set(pod, "update", key, fields, {fleet.github.server: "read-only"})

    assert (fleet.reach(pod, key), _listed(pod, key)) == before


def test_a_first_row_made_while_the_save_waits_is_kept(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    key: Final = scenario.key(team_id=fleet.team)
    servers: Final = [fleet.github.server, fleet.slack.server]
    grants: Final[dict[str, JsonValue]] = {"mcp_auth_profiles": {fleet.github.server: "read-only"}}
    with ThreadPoolExecutor(1) as pool, psycopg.connect(os.environ["DATABASE_URL"]) as holder:
        holder.execute('SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = %s FOR UPDATE', (key_holder(key).id,))
        waiting: Final = pool.submit(pod.request, "POST", "/key/update", {"key": key, "object_permission": grants})
        eventually(lambda: _blocked(os.environ["DATABASE_URL"]), bool, seconds=30)
        row: Final = str(uuid.uuid4())
        holder.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) VALUES (%s, %s)',
            (row, servers),
        )
        holder.execute(
            'UPDATE "LiteLLM_VerificationToken" SET object_permission_id = %s WHERE token = %s',
            (row, key_holder(key).id),
        )
        holder.commit()
        answer: Final = waiting.result(timeout=60)

    assert answer.status_code == 200, answer.text
    after: Final = permission_of(key_holder(key))
    assert after is not None
    assert (after["mcp_servers"], after["mcp_auth_profiles"]) == (servers, grants["mcp_auth_profiles"])


def _blocked(database_url: str) -> bool:
    with psycopg.connect(database_url) as connection:
        found: Final = connection.execute(
            "SELECT 1 FROM pg_stat_activity WHERE wait_event_type = 'Lock' AND query LIKE '%FOR UPDATE' "
            "AND datname = current_database()"
        ).fetchone()
    return found is not None


@pytest.fixture(scope="module")
def scoping_cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    sections: Final = {
        "general_settings": {"user_url_allowed_hosts": ["127.0.0.1"], "mcp_allow_all_keys_respects_mcp_scope": True}
    }
    with account_cluster(tmp_path_factory.mktemp("account-reach-scoped"), sections=sections) as value:
        yield value


@pytest.mark.parametrize("team_lists", (True, False), ids=("team-lists-servers", "team-lists-none"))
@pytest.mark.parametrize("setting", ("off", "on"))
def test_a_setting_that_scopes_an_empty_list_refuses_the_account_alone(
    cluster: Cluster, scoping_cluster: Cluster, monkeypatch: pytest.MonkeyPatch, setting: str, team_lists: bool
) -> None:
    chosen: Final = scoping_cluster if setting == "on" else cluster
    use_cluster_database(chosen, monkeypatch)
    pod: Final = chosen.pod
    with pod.scenario() as scenario, _fleet(scenario) as fleet:
        with tickets_server(scenario, allow_all_keys=True) as opened:
            key: Final = scenario.key(team_id=fleet.team if team_lists else scenario.team())
            logins: Final = fleet.reach(pod, key), opened.credential(pod, key)
            names: Final = _listed(pod, key)
            grants: Final[dict[str, JsonValue]] = {fleet.github.server: "read-only"}

            if setting == "on":
                _refused(pod, "update", key, grants)
                assert (fleet.reach(pod, key), opened.credential(pod, key)) == logins
            else:
                _set(pod, "update", key, {}, grants)
                assert opened.credential(pod, key) == logins[1]
            assert _listed(pod, key) == names
