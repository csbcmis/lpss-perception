from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class VehicleClass(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    VEHICLE_CLASS_UNKNOWN: _ClassVar[VehicleClass]
    VEHICLE_CLASS_CAR: _ClassVar[VehicleClass]
    VEHICLE_CLASS_MOTORCYCLE: _ClassVar[VehicleClass]
    VEHICLE_CLASS_BUS: _ClassVar[VehicleClass]
    VEHICLE_CLASS_TRUCK: _ClassVar[VehicleClass]

class AlertReason(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ALERT_REASON_UNSPECIFIED: _ClassVar[AlertReason]
    ALERT_REASON_NOT_REGISTERED: _ClassVar[AlertReason]
    ALERT_REASON_PLATE_UNREADABLE: _ClassVar[AlertReason]
    ALERT_REASON_WRONG_WAY: _ClassVar[AlertReason]
    ALERT_REASON_EXPIRED: _ClassVar[AlertReason]

class AlertState(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ALERT_STATE_UNSPECIFIED: _ClassVar[AlertState]
    ALERT_STATE_ACTIVE: _ClassVar[AlertState]
    ALERT_STATE_ACKNOWLEDGED: _ClassVar[AlertState]
    ALERT_STATE_CLEARED: _ClassVar[AlertState]
VEHICLE_CLASS_UNKNOWN: VehicleClass
VEHICLE_CLASS_CAR: VehicleClass
VEHICLE_CLASS_MOTORCYCLE: VehicleClass
VEHICLE_CLASS_BUS: VehicleClass
VEHICLE_CLASS_TRUCK: VehicleClass
ALERT_REASON_UNSPECIFIED: AlertReason
ALERT_REASON_NOT_REGISTERED: AlertReason
ALERT_REASON_PLATE_UNREADABLE: AlertReason
ALERT_REASON_WRONG_WAY: AlertReason
ALERT_REASON_EXPIRED: AlertReason
ALERT_STATE_UNSPECIFIED: AlertState
ALERT_STATE_ACTIVE: AlertState
ALERT_STATE_ACKNOWLEDGED: AlertState
ALERT_STATE_CLEARED: AlertState

class ClientInfo(_message.Message):
    __slots__ = ("client_id", "client_kind", "version")
    CLIENT_ID_FIELD_NUMBER: _ClassVar[int]
    CLIENT_KIND_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    client_id: str
    client_kind: str
    version: str
    def __init__(self, client_id: _Optional[str] = ..., client_kind: _Optional[str] = ..., version: _Optional[str] = ...) -> None: ...

class GroundTrack(_message.Message):
    __slots__ = ("global_track_id", "ground_x", "ground_y", "speed_mps", "heading_deg", "vehicle_class", "source_cameras", "plate", "first_seen_ms", "updated_ms", "lost")
    GLOBAL_TRACK_ID_FIELD_NUMBER: _ClassVar[int]
    GROUND_X_FIELD_NUMBER: _ClassVar[int]
    GROUND_Y_FIELD_NUMBER: _ClassVar[int]
    SPEED_MPS_FIELD_NUMBER: _ClassVar[int]
    HEADING_DEG_FIELD_NUMBER: _ClassVar[int]
    VEHICLE_CLASS_FIELD_NUMBER: _ClassVar[int]
    SOURCE_CAMERAS_FIELD_NUMBER: _ClassVar[int]
    PLATE_FIELD_NUMBER: _ClassVar[int]
    FIRST_SEEN_MS_FIELD_NUMBER: _ClassVar[int]
    UPDATED_MS_FIELD_NUMBER: _ClassVar[int]
    LOST_FIELD_NUMBER: _ClassVar[int]
    global_track_id: int
    ground_x: float
    ground_y: float
    speed_mps: float
    heading_deg: float
    vehicle_class: VehicleClass
    source_cameras: _containers.RepeatedScalarFieldContainer[str]
    plate: str
    first_seen_ms: int
    updated_ms: int
    lost: bool
    def __init__(self, global_track_id: _Optional[int] = ..., ground_x: _Optional[float] = ..., ground_y: _Optional[float] = ..., speed_mps: _Optional[float] = ..., heading_deg: _Optional[float] = ..., vehicle_class: _Optional[_Union[VehicleClass, str]] = ..., source_cameras: _Optional[_Iterable[str]] = ..., plate: _Optional[str] = ..., first_seen_ms: _Optional[int] = ..., updated_ms: _Optional[int] = ..., lost: _Optional[bool] = ...) -> None: ...

class PlateRead(_message.Message):
    __slots__ = ("camera_id", "local_track_id", "global_track_id", "plate", "raw_text", "confidence", "format_ok", "char_height_px", "box_x1", "box_y1", "box_x2", "box_y2", "captured_ms", "snapshot_ref", "plate_crop_jpeg", "agreement", "sample_count", "plate_box_x1", "plate_box_y1", "plate_box_x2", "plate_box_y2", "vehicle_crop_jpeg", "vehicle_class")
    CAMERA_ID_FIELD_NUMBER: _ClassVar[int]
    LOCAL_TRACK_ID_FIELD_NUMBER: _ClassVar[int]
    GLOBAL_TRACK_ID_FIELD_NUMBER: _ClassVar[int]
    PLATE_FIELD_NUMBER: _ClassVar[int]
    RAW_TEXT_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    FORMAT_OK_FIELD_NUMBER: _ClassVar[int]
    CHAR_HEIGHT_PX_FIELD_NUMBER: _ClassVar[int]
    BOX_X1_FIELD_NUMBER: _ClassVar[int]
    BOX_Y1_FIELD_NUMBER: _ClassVar[int]
    BOX_X2_FIELD_NUMBER: _ClassVar[int]
    BOX_Y2_FIELD_NUMBER: _ClassVar[int]
    CAPTURED_MS_FIELD_NUMBER: _ClassVar[int]
    SNAPSHOT_REF_FIELD_NUMBER: _ClassVar[int]
    PLATE_CROP_JPEG_FIELD_NUMBER: _ClassVar[int]
    AGREEMENT_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_COUNT_FIELD_NUMBER: _ClassVar[int]
    PLATE_BOX_X1_FIELD_NUMBER: _ClassVar[int]
    PLATE_BOX_Y1_FIELD_NUMBER: _ClassVar[int]
    PLATE_BOX_X2_FIELD_NUMBER: _ClassVar[int]
    PLATE_BOX_Y2_FIELD_NUMBER: _ClassVar[int]
    VEHICLE_CROP_JPEG_FIELD_NUMBER: _ClassVar[int]
    VEHICLE_CLASS_FIELD_NUMBER: _ClassVar[int]
    camera_id: str
    local_track_id: int
    global_track_id: int
    plate: str
    raw_text: str
    confidence: float
    format_ok: bool
    char_height_px: float
    box_x1: int
    box_y1: int
    box_x2: int
    box_y2: int
    captured_ms: int
    snapshot_ref: str
    plate_crop_jpeg: bytes
    agreement: float
    sample_count: int
    plate_box_x1: int
    plate_box_y1: int
    plate_box_x2: int
    plate_box_y2: int
    vehicle_crop_jpeg: bytes
    vehicle_class: str
    def __init__(self, camera_id: _Optional[str] = ..., local_track_id: _Optional[int] = ..., global_track_id: _Optional[int] = ..., plate: _Optional[str] = ..., raw_text: _Optional[str] = ..., confidence: _Optional[float] = ..., format_ok: _Optional[bool] = ..., char_height_px: _Optional[float] = ..., box_x1: _Optional[int] = ..., box_y1: _Optional[int] = ..., box_x2: _Optional[int] = ..., box_y2: _Optional[int] = ..., captured_ms: _Optional[int] = ..., snapshot_ref: _Optional[str] = ..., plate_crop_jpeg: _Optional[bytes] = ..., agreement: _Optional[float] = ..., sample_count: _Optional[int] = ..., plate_box_x1: _Optional[int] = ..., plate_box_y1: _Optional[int] = ..., plate_box_x2: _Optional[int] = ..., plate_box_y2: _Optional[int] = ..., vehicle_crop_jpeg: _Optional[bytes] = ..., vehicle_class: _Optional[str] = ...) -> None: ...

class SubscribeRequest(_message.Message):
    __slots__ = ("client", "camera_ids")
    CLIENT_FIELD_NUMBER: _ClassVar[int]
    CAMERA_IDS_FIELD_NUMBER: _ClassVar[int]
    client: ClientInfo
    camera_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, client: _Optional[_Union[ClientInfo, _Mapping]] = ..., camera_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class SnapshotRequest(_message.Message):
    __slots__ = ("snapshot_ref",)
    SNAPSHOT_REF_FIELD_NUMBER: _ClassVar[int]
    snapshot_ref: str
    def __init__(self, snapshot_ref: _Optional[str] = ...) -> None: ...

class SnapshotReply(_message.Message):
    __slots__ = ("found", "jpeg", "camera_id", "captured_ms")
    FOUND_FIELD_NUMBER: _ClassVar[int]
    JPEG_FIELD_NUMBER: _ClassVar[int]
    CAMERA_ID_FIELD_NUMBER: _ClassVar[int]
    CAPTURED_MS_FIELD_NUMBER: _ClassVar[int]
    found: bool
    jpeg: bytes
    camera_id: str
    captured_ms: int
    def __init__(self, found: _Optional[bool] = ..., jpeg: _Optional[bytes] = ..., camera_id: _Optional[str] = ..., captured_ms: _Optional[int] = ...) -> None: ...

class ActiveTracksRequest(_message.Message):
    __slots__ = ("client",)
    CLIENT_FIELD_NUMBER: _ClassVar[int]
    client: ClientInfo
    def __init__(self, client: _Optional[_Union[ClientInfo, _Mapping]] = ...) -> None: ...

class ActiveTracksReply(_message.Message):
    __slots__ = ("tracks", "as_of_ms")
    TRACKS_FIELD_NUMBER: _ClassVar[int]
    AS_OF_MS_FIELD_NUMBER: _ClassVar[int]
    tracks: _containers.RepeatedCompositeFieldContainer[GroundTrack]
    as_of_ms: int
    def __init__(self, tracks: _Optional[_Iterable[_Union[GroundTrack, _Mapping]]] = ..., as_of_ms: _Optional[int] = ...) -> None: ...

class ImagePoint(_message.Message):
    __slots__ = ("x", "y")
    X_FIELD_NUMBER: _ClassVar[int]
    Y_FIELD_NUMBER: _ClassVar[int]
    x: float
    y: float
    def __init__(self, x: _Optional[float] = ..., y: _Optional[float] = ...) -> None: ...

class CameraSettings(_message.Message):
    __slots__ = ("camera_id", "reads_plates", "region", "region_width", "region_height")
    CAMERA_ID_FIELD_NUMBER: _ClassVar[int]
    READS_PLATES_FIELD_NUMBER: _ClassVar[int]
    REGION_FIELD_NUMBER: _ClassVar[int]
    REGION_WIDTH_FIELD_NUMBER: _ClassVar[int]
    REGION_HEIGHT_FIELD_NUMBER: _ClassVar[int]
    camera_id: str
    reads_plates: bool
    region: _containers.RepeatedCompositeFieldContainer[ImagePoint]
    region_width: int
    region_height: int
    def __init__(self, camera_id: _Optional[str] = ..., reads_plates: _Optional[bool] = ..., region: _Optional[_Iterable[_Union[ImagePoint, _Mapping]]] = ..., region_width: _Optional[int] = ..., region_height: _Optional[int] = ...) -> None: ...

class ApplySettingsRequest(_message.Message):
    __slots__ = ("client", "cameras")
    CLIENT_FIELD_NUMBER: _ClassVar[int]
    CAMERAS_FIELD_NUMBER: _ClassVar[int]
    client: ClientInfo
    cameras: _containers.RepeatedCompositeFieldContainer[CameraSettings]
    def __init__(self, client: _Optional[_Union[ClientInfo, _Mapping]] = ..., cameras: _Optional[_Iterable[_Union[CameraSettings, _Mapping]]] = ...) -> None: ...

class ApplySettingsReply(_message.Message):
    __slots__ = ("applied", "unknown", "rejected")
    APPLIED_FIELD_NUMBER: _ClassVar[int]
    UNKNOWN_FIELD_NUMBER: _ClassVar[int]
    REJECTED_FIELD_NUMBER: _ClassVar[int]
    applied: _containers.RepeatedScalarFieldContainer[str]
    unknown: _containers.RepeatedScalarFieldContainer[str]
    rejected: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, applied: _Optional[_Iterable[str]] = ..., unknown: _Optional[_Iterable[str]] = ..., rejected: _Optional[_Iterable[str]] = ...) -> None: ...

class CameraHealth(_message.Message):
    __slots__ = ("camera_id", "connected", "fps", "source_fps", "last_frame_ms", "dropped_frames", "inference_ms", "alpr_enabled", "calibrated", "last_error")
    CAMERA_ID_FIELD_NUMBER: _ClassVar[int]
    CONNECTED_FIELD_NUMBER: _ClassVar[int]
    FPS_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FPS_FIELD_NUMBER: _ClassVar[int]
    LAST_FRAME_MS_FIELD_NUMBER: _ClassVar[int]
    DROPPED_FRAMES_FIELD_NUMBER: _ClassVar[int]
    INFERENCE_MS_FIELD_NUMBER: _ClassVar[int]
    ALPR_ENABLED_FIELD_NUMBER: _ClassVar[int]
    CALIBRATED_FIELD_NUMBER: _ClassVar[int]
    LAST_ERROR_FIELD_NUMBER: _ClassVar[int]
    camera_id: str
    connected: bool
    fps: float
    source_fps: float
    last_frame_ms: int
    dropped_frames: int
    inference_ms: float
    alpr_enabled: bool
    calibrated: bool
    last_error: str
    def __init__(self, camera_id: _Optional[str] = ..., connected: _Optional[bool] = ..., fps: _Optional[float] = ..., source_fps: _Optional[float] = ..., last_frame_ms: _Optional[int] = ..., dropped_frames: _Optional[int] = ..., inference_ms: _Optional[float] = ..., alpr_enabled: _Optional[bool] = ..., calibrated: _Optional[bool] = ..., last_error: _Optional[str] = ...) -> None: ...

class HealthRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HealthReply(_message.Message):
    __slots__ = ("cameras", "server_time_ms", "model_name", "alpr_name")
    CAMERAS_FIELD_NUMBER: _ClassVar[int]
    SERVER_TIME_MS_FIELD_NUMBER: _ClassVar[int]
    MODEL_NAME_FIELD_NUMBER: _ClassVar[int]
    ALPR_NAME_FIELD_NUMBER: _ClassVar[int]
    cameras: _containers.RepeatedCompositeFieldContainer[CameraHealth]
    server_time_ms: int
    model_name: str
    alpr_name: str
    def __init__(self, cameras: _Optional[_Iterable[_Union[CameraHealth, _Mapping]]] = ..., server_time_ms: _Optional[int] = ..., model_name: _Optional[str] = ..., alpr_name: _Optional[str] = ...) -> None: ...

class TrafficClassCount(_message.Message):
    __slots__ = ("vehicle_class", "tracks")
    VEHICLE_CLASS_FIELD_NUMBER: _ClassVar[int]
    TRACKS_FIELD_NUMBER: _ClassVar[int]
    vehicle_class: str
    tracks: int
    def __init__(self, vehicle_class: _Optional[str] = ..., tracks: _Optional[int] = ...) -> None: ...

class TrafficStat(_message.Message):
    __slots__ = ("camera_id", "window_start_ms", "window_seconds", "total_tracks", "classes")
    CAMERA_ID_FIELD_NUMBER: _ClassVar[int]
    WINDOW_START_MS_FIELD_NUMBER: _ClassVar[int]
    WINDOW_SECONDS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_TRACKS_FIELD_NUMBER: _ClassVar[int]
    CLASSES_FIELD_NUMBER: _ClassVar[int]
    camera_id: str
    window_start_ms: int
    window_seconds: int
    total_tracks: int
    classes: _containers.RepeatedCompositeFieldContainer[TrafficClassCount]
    def __init__(self, camera_id: _Optional[str] = ..., window_start_ms: _Optional[int] = ..., window_seconds: _Optional[int] = ..., total_tracks: _Optional[int] = ..., classes: _Optional[_Iterable[_Union[TrafficClassCount, _Mapping]]] = ...) -> None: ...

class Alert(_message.Message):
    __slots__ = ("alert_id", "global_track_id", "plate", "reason", "state", "vehicle_class", "ground_x", "ground_y", "speed_mps", "heading_deg", "eta_to_checkpoint_sec", "plate_crop_jpeg", "snapshot_ref", "raised_ms", "updated_ms", "camera_id", "vehicle_crop_jpeg", "certificate_type", "certificate_expiry", "evidence_jpeg")
    ALERT_ID_FIELD_NUMBER: _ClassVar[int]
    GLOBAL_TRACK_ID_FIELD_NUMBER: _ClassVar[int]
    PLATE_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    VEHICLE_CLASS_FIELD_NUMBER: _ClassVar[int]
    GROUND_X_FIELD_NUMBER: _ClassVar[int]
    GROUND_Y_FIELD_NUMBER: _ClassVar[int]
    SPEED_MPS_FIELD_NUMBER: _ClassVar[int]
    HEADING_DEG_FIELD_NUMBER: _ClassVar[int]
    ETA_TO_CHECKPOINT_SEC_FIELD_NUMBER: _ClassVar[int]
    PLATE_CROP_JPEG_FIELD_NUMBER: _ClassVar[int]
    SNAPSHOT_REF_FIELD_NUMBER: _ClassVar[int]
    RAISED_MS_FIELD_NUMBER: _ClassVar[int]
    UPDATED_MS_FIELD_NUMBER: _ClassVar[int]
    CAMERA_ID_FIELD_NUMBER: _ClassVar[int]
    VEHICLE_CROP_JPEG_FIELD_NUMBER: _ClassVar[int]
    CERTIFICATE_TYPE_FIELD_NUMBER: _ClassVar[int]
    CERTIFICATE_EXPIRY_FIELD_NUMBER: _ClassVar[int]
    EVIDENCE_JPEG_FIELD_NUMBER: _ClassVar[int]
    alert_id: str
    global_track_id: int
    plate: str
    reason: AlertReason
    state: AlertState
    vehicle_class: VehicleClass
    ground_x: float
    ground_y: float
    speed_mps: float
    heading_deg: float
    eta_to_checkpoint_sec: float
    plate_crop_jpeg: bytes
    snapshot_ref: str
    raised_ms: int
    updated_ms: int
    camera_id: str
    vehicle_crop_jpeg: bytes
    certificate_type: str
    certificate_expiry: str
    evidence_jpeg: bytes
    def __init__(self, alert_id: _Optional[str] = ..., global_track_id: _Optional[int] = ..., plate: _Optional[str] = ..., reason: _Optional[_Union[AlertReason, str]] = ..., state: _Optional[_Union[AlertState, str]] = ..., vehicle_class: _Optional[_Union[VehicleClass, str]] = ..., ground_x: _Optional[float] = ..., ground_y: _Optional[float] = ..., speed_mps: _Optional[float] = ..., heading_deg: _Optional[float] = ..., eta_to_checkpoint_sec: _Optional[float] = ..., plate_crop_jpeg: _Optional[bytes] = ..., snapshot_ref: _Optional[str] = ..., raised_ms: _Optional[int] = ..., updated_ms: _Optional[int] = ..., camera_id: _Optional[str] = ..., vehicle_crop_jpeg: _Optional[bytes] = ..., certificate_type: _Optional[str] = ..., certificate_expiry: _Optional[str] = ..., evidence_jpeg: _Optional[bytes] = ...) -> None: ...

class AcknowledgeRequest(_message.Message):
    __slots__ = ("client", "alert_id", "note")
    CLIENT_FIELD_NUMBER: _ClassVar[int]
    ALERT_ID_FIELD_NUMBER: _ClassVar[int]
    NOTE_FIELD_NUMBER: _ClassVar[int]
    client: ClientInfo
    alert_id: str
    note: str
    def __init__(self, client: _Optional[_Union[ClientInfo, _Mapping]] = ..., alert_id: _Optional[str] = ..., note: _Optional[str] = ...) -> None: ...

class AcknowledgeReply(_message.Message):
    __slots__ = ("accepted", "message")
    ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    accepted: bool
    message: str
    def __init__(self, accepted: _Optional[bool] = ..., message: _Optional[str] = ...) -> None: ...

class SubscribeAlertsRequest(_message.Message):
    __slots__ = ("client", "replay_active")
    CLIENT_FIELD_NUMBER: _ClassVar[int]
    REPLAY_ACTIVE_FIELD_NUMBER: _ClassVar[int]
    client: ClientInfo
    replay_active: bool
    def __init__(self, client: _Optional[_Union[ClientInfo, _Mapping]] = ..., replay_active: _Optional[bool] = ...) -> None: ...
