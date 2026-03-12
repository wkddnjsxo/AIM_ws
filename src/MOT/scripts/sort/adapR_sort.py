import numpy as np
from filterpy.kalman import KalmanFilter

np.random.seed(0)


def linear_assignment(cost_matrix):
    try:
        import lap
        _, x, y = lap.lapjv(cost_matrix, extend_cost=True)
        return np.array([[y[i],i] for i in x if i >= 0]) #
    except ImportError:
        from scipy.optimize import linear_sum_assignment
        x, y = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(x, y)))


def iou_batch(bb_test, bb_gt):
    """
    From SORT: Computes IOU between two bboxes in the form [x1,y1,x2,y2]
    """
    #넘파이  브로드캐스팅으로 (N,M,4)로 맞춤
    bb_gt = np.expand_dims(bb_gt, 0) #ex) (M,4) -> (1,M,4)
    bb_test = np.expand_dims(bb_test, 1) #ex) (N,4) -> (N,1,4)
    
    #교집합 구하기
    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h

    #IOU계산 (교집합 면적 / 합집합면적)   ex) area(test) + area(gt) - 교집합
    o = wh / ((bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])                                      
        + (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1]) - wh)                                              
    return(o)  


def convert_bbox_to_z(bbox):
    """
    Takes a bounding box in the form [x1,y1,x2,y2] and returns z in the form
        [x,y,s,r] where x,y is the centre of the box and s is the scale/area and r is
        the aspect ratio
    """
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w/2.
    y = bbox[1] + h/2.
    s = w * h    #scale is just area
    r = w / float(h)
    return np.array([x, y, s, r]).reshape((4, 1))


def convert_x_to_bbox(x,score=None):
    """
    Takes a bounding box in the centre form [x,y,s,r] and returns it in the form
        [x1,y1,x2,y2] where x1,y1 is the top left and x2,y2 is the bottom right
    """
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w
    if(score==None):
        return np.array([x[0]-w/2.,x[1]-h/2.,x[0]+w/2.,x[1]+h/2.]).reshape((1,4))
    else:
        return np.array([x[0]-w/2.,x[1]-h/2.,x[0]+w/2.,x[1]+h/2.,score]).reshape((1,5))


class KalmanBoxTracker(object):
    """
    predict:관측이 없을 수도 있는 프레임 진행
    update:관측이 들어와서 매칭 성공한 프레임
    """
    count = 0
    def __init__(self,bbox):
        '''
        define constant velocity model
        상태벡터 7차원(x,y,s,r,dx,dy,ds)
        관측값 4차원(x,y,s,r)
        '''
        self.kf = KalmanFilter(dim_x=7, dim_z=4) 
        
        #상태 벡터
        self.kf.F =np.array([[1,0,0,0,1,0,0]
                            ,[0,1,0,0,0,1,0]
                            ,[0,0,1,0,0,0,1]
                            ,[0,0,0,1,0,0,0]
                            ,[0,0,0,0,1,0,0]
                            ,[0,0,0,0,0,1,0]
                            ,[0,0,0,0,0,0,1]])
        
        #관측 벡터
        self.kf.H =np.array([[1,0,0,0,0,0,0]
                            ,[0,1,0,0,0,0,0]
                            ,[0,0,1,0,0,0,0]
                            ,[0,0,0,1,0,0,0]])
        '''
        관측 노이즈 공분산(크면 관측 부정확)
        s,r 값을 키워 덜 믿겟다는 의도
        '''
        self.kf.R[2:,2:] *= 10.

        '''
        예측에 대한 불확실도
        dx,dy,ds(속도성분들)
        처음에 속도에 대한 정보를 거의 모르니 속도 추정을 키워 불확실성을 키움 
        '''
        self.kf.P[4:,4:] *= 1000. 
        
        #위치 크기도 초반에는 불확실하니 크기 키움
        self.kf.P *= 10.

        '''
        예측 : 관측보기전
        프로세스노이즈(예측공분산)
        ds를 작게 만듦
        면적변화속도 예측을 더 믿음 -> 관측이 튀어도 천천히 따라감
        '''
        self.kf.Q[-1,-1] *= 0.01
        self.kf.Q[4:,4:] *= 0.01

        #바운딩박스의 정보를 상태벡터에 대입
        self.kf.x[:4] = convert_bbox_to_z(bbox)

        self.alpha = 10.0

        self.base_R = self.kf.R.copy()

        #마지막으로 검출과 매칭된 이후 몇 프레임 지났는지(검출기가 몇 프레임 놓쳤는지 세는 카운터)
        self.time_since_update = 0
        
        #트랙 고유 id
        self.id = KalmanBoxTracker.count
        
        #새트랙이 생길때마다 카운트 증가
        KalmanBoxTracker.count += 1
        
        #최근 예측결과 저장
        self.history = []
        
        #이 트랙이 detection과 매칭된 총 횟수(이 트랙이 진짜 물체인지 판단하는 근거)
        self.hits = 0

        #최근에 연속으로 매칭된 횟수(몇프레임 연속으로 매칭된 트랙만 확정)
        self.hit_streak = 0
        
        #이 트랙이 얼마나 살아있었는지
        self.age = 0

    def adap_R(self, conf):
        
        return self.alpha ** (1-conf)
    
    def update(self,bbox,conf=None):
        
        if conf is None:
            conf = bbox[5]
        
        else:
            conf =1.0

        scale = self.adap_R(conf)
        self.kf.R = scale * self.base_R 

        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))

    def predict(self):
        '''
        s+ds<=0이면 ds를 0으로 만든다(안정장치)
        '''
        if((self.kf.x[6]+self.kf.x[2])<=0):
            self.kf.x[6] *= 0.0

        
        self.kf.predict()
        #예측을 한다는건 트랙이 하나 진행됐음을 의미
        self.age += 1

        if(self.time_since_update>0):
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(convert_x_to_bbox(self.kf.x))
        return self.history[-1]

    #현재 추정된 바운딩박스 주십쇼
    def get_state(self):
        """
        Returns the current bounding box estimate.
        """
        return convert_x_to_bbox(self.kf.x)


def associate_detections_to_trackers(detections,trackers,iou_threshold = 0.3):

    """
    검출기와 추적기를 매칭해주는 함수

    """
    
    #기존 트랙이 없으면 매칭할 수 없음
    if(len(trackers)==0):
        return np.empty((0,2),dtype=int), np.arange(len(detections)), np.empty((0,5),dtype=int)


    #iou행렬 계산
    iou_matrix = iou_batch(detections, trackers)

    #iou 행렬이 비어있지 않으면 진행
    if min(iou_matrix.shape) > 0:
        #threshold이상인것만 1로 만듦
        a = (iou_matrix > iou_threshold).astype(np.int32)

        #한 검출이 여러 추적이랑 겹치지 않고 한 트랙이 여러 검출과 겹치지 않을 경우
        #그대로 매칭함.
        #a.sum(1)-> 행끼리의 합, a.sum(0)->열끼리의 합
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1) #d_index,t_index 쌍을 만듦
        
        #복잡한 경우(겹침 많을때)
        #헝가리안 알고리즘 사용
        else:
            matched_indices = linear_assignment(-iou_matrix)
    
    else:
        matched_indices = np.empty(shape=(0,2))

    #매칭안된 검출 저장
    unmatched_detections = []
    for d, det in enumerate(detections):
        if(d not in matched_indices[:,0]):
            unmatched_detections.append(d)

    #매칭안된 추적 저장
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if(t not in matched_indices[:,1]):
            unmatched_trackers.append(t)

    
    matches = []
    for m in matched_indices:
        #threshold미만인것들 솎아냄
        if(iou_matrix[m[0], m[1]]<iou_threshold):
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        
        else:
            matches.append(m.reshape(1,2))
    
    if(len(matches)==0):
        matches = np.empty((0,2),dtype=int)
    else:
        matches = np.concatenate(matches,axis=0)

    #매칭되지 않은 것은 새로운 물체일 수 있음
    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


class Sort(object):
    def __init__(self, max_age=1, min_hits=3, iou_threshold=0.3):
        """
        Sets key parameters for SORT
        """
        #관측이 끊겨도 트랙을 몇 프레임까지 유지할지
        self.max_age = max_age
        #트랙이 진짜라고 인정되기 위한 연속 매칭 기준
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        #지금 몇번째 프레임인지
        self.frame_count = 0

    def update(self, dets=np.empty((0, 5))):
        """
        Params:
        dets - a numpy array of detections in the format [[x1,y1,x2,y2,score],[x1,y1,x2,y2,score],...]
        Requires: this method must be called once for each frame even with empty detections (use np.empty((0, 5)) for frames without detections).
        Returns the a similar array, where the last column is the object ID.

        NOTE: The number of objects returned may differ from the number of detections provided.
        """
        self.frame_count += 1
        
        # get predicted locations from existing trackers.
        trks = np.zeros((len(self.trackers), 5))
        #예측값이 NaN인 이상 트랙 삭제 후보 리스트
        to_del = []
        #최종 반환 리스트
        ret = []

        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[0]
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0] # -> trks의 해당 인덱스도 이 값으로 바뀜
            
            if np.any(np.isnan(pos)):
                to_del.append(t)
        
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):#뒤에서부터 pop을 해야 인덱스 안 꼬임
            self.trackers.pop(t)

        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(dets,trks, self.iou_threshold)
        predict = []
        # update matched trackers with assigned detections
        for m in matched:
            predict.append(trks[m[1]].copy())
            bbox = dets[m[0], :4]
            conf = dets[m[0], 4]   # dets에 score가 있다면
            self.trackers[m[1]].update(bbox, conf)

        # create and initialise new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i,:])
            self.trackers.append(trk)

        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]
            #마지막 업데이트이후 0프레임 지나고 연속매칭될경우(초반프레임엔 봐줌)
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                ret.append(np.concatenate((d,[trk.id+1])).reshape(1,-1)) # +1 as MOT benchmark requires positive
            i -= 1
            # 관측을 오래 못받을 경우 삭제
            if(trk.time_since_update > self.max_age):
                self.trackers.pop(i)
        if(len(ret)>0):
            tracks = np.concatenate(ret)
        else:
            tracks = np.empty((0,5))

        if predict is None or len(predict) ==0:
            predict = np.empty((0,5), dtype= np.float32)
        else:
            predict = np.asarray(predict, dtype=np.float32)
            
        return tracks,predict