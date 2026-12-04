from typing import (
    Any,
    Dict,
    Sequence,
    Optional,
    List,
    Tuple,
    final,
    Union,
    Protocol,
    type_check_only,
    TypedDict
)

NativeColumns = Dict[str, List[Any]]

@type_check_only
class VoiceData(TypedDict):
    tick: int
    steamid: int
    bytes: bytes

@type_check_only
class WantedPropStateProtocol(Protocol):
    prop: str
    state: Union[bool, str, int, float]

@final
class WantedPropState:
    def __new__(cls, prop: str, state: Union[bool, str, int, float]) -> WantedPropState: ...

@final
class DemoParser:
    def __new__(cls, demo_path: str) -> DemoParser: ...
    def parse_header(self) -> Dict[str, str]: ...
    def list_updated_fields(self) -> List[str]: ...
    def list_game_events(self) -> List[str]: ...
    def parse_grenades(
        self, *, extra: Optional[Sequence[str]] = None, grenades: bool = True
    ) -> NativeColumns: ...
    def parse_infernos(
        self, *, extra: Optional[Sequence[str]] = None
    ) -> NativeColumns: ...
    def parse_utility_effects(
        self, *, extra: Optional[Sequence[str]] = None
    ) -> NativeColumns: ...
    def parse_player_info(self) -> NativeColumns: ...
    def parse_item_drops(self) -> NativeColumns: ...
    def parse_skins(self) -> NativeColumns: ...
    def parse_event(
        self,
        event_name: str,
        *,
        player: Optional[Sequence[str]] = None,
        other: Optional[Sequence[str]] = None,
    ) -> NativeColumns: ...
    def parse_events(
        self,
        event_name: Sequence[str],
        *,
        player: Optional[Sequence[str]] = None,
        other: Optional[Sequence[str]] = None,
    ) -> List[Tuple[str, NativeColumns]]: ...
    def parse_voice(self) -> List[VoiceData]: ...
    def write_replay_parquet(
        self,
        output_path: str,
        wanted_props: Sequence[str],
        ticks: Sequence[int],
        round_numbers: Sequence[int],
    ) -> dict: ...
    @staticmethod
    def decode_smoke_voxel_journal(
        data: bytes,
        declared_size: int,
        detonation_pos: Sequence[float],
        max_seq: Optional[int] = None,
    ) -> List[dict]: ...
    @staticmethod
    def read_replay_parquet_round(
        parquet_path: str,
        row_group: int,
    ) -> NativeColumns: ...
    @staticmethod
    def read_replay_parquet_round_binary(
        parquet_path: str,
        row_group: int,
        sample_ticks: Sequence[int],
        metadata_json: str,
    ) -> bytes: ...
    def parse_ticks(
        self,
        wanted_props: Sequence[str],
        *,
        players: Optional[Sequence[int]] = None,
        ticks: Optional[Sequence[int]] = None,
        prop_states: Optional[
            Sequence[WantedPropStateProtocol | WantedPropState]
        ] = None,
    ) -> NativeColumns:
        """Parse the specified props.

        Args:
            wanted_props (Sequence[str]): The props to parse for each player at each tick.
            player (Optional[Sequence[int]]): Sequence of Steam IDs of the players to parse.
                `None` or an empty Sequence means all players. Defaults to `None`.
            ticks (Optional[Sequence[int]]): Sequence of ticks to parse.
                `None` or an empty Sequence means all ticks. Defaults to `None`.

        Returns:
            NativeColumns: Column-oriented parsed props for each player at each tick.
        """

__all__ = ["DemoParser", "WantedPropState"]
