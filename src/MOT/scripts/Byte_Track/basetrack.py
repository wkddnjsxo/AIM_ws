import numpy as np
from collections import OrderedDict


class TrackState(object):
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class BaseTrack(object):
    #트랙 id
    _count = 0

    track_id = 0
    
    #트랙이 활성화되어 추적 중인지
    is_activated = False
    
    #현재 트랙 사애
    state = TrackState.New

    #트랙의 과거상태
    history = OrderedDict()
    
    #외형특징 저장리스트
    features = []
    
    #현재 최신 특징
    curr_feature = None
    score = 0
    
    #이 트랙이 처음 시작된 프레임번호
    start_frame = 0
    
    #마지막으로 업데이트된 프레임 번호
    frame_id = 0
    
    #검출과 매칭된지 얼마나 지났는지
    time_since_update = 0

    # multi-camera
    location = (np.inf, np.inf)

    #트랙이 마지막으로 존재했던 프레임 돌려줌
    @property
    def end_frame(self):
        return self.frame_id

    #새트랙 id발급
    @staticmethod
    def next_id():
        BaseTrack._count += 1
        return BaseTrack._count

    def activate(self, *args):
        raise NotImplementedError

    def predict(self):
        raise NotImplementedError

    def update(self, *args, **kwargs):
        raise NotImplementedError

    #트랙 상태 lost로 바꿈
    def mark_lost(self):
        self.state = TrackState.Lost

    #트랙을 완전히 제거 상태로 바꿈
    def mark_removed(self):
        self.state = TrackState.Removed