import os.path
import time

import cv2
import numpy as np
import torch
from PySide6.QtCore import QThread, Signal
from pathlib import Path

from yolocode.yolov8.data import load_inference_source
from yolocode.yolov8.data.augment import classify_transforms, LetterBox
from yolocode.yolov8.data.utils import IMG_FORMATS, VID_FORMATS
from yolocode.yolov8.engine.predictor import STREAM_WARNING
from yolocode.yolov8.engine.results import Results
from models.common import AutoBackend
from yolocode.yolov8.utils import callbacks, ops, LOGGER, colorstr, MACOS, WINDOWS
from collections import defaultdict
from yolocode.yolov5.utils.general import increment_path
from yolocode.yolov8.utils.checks import check_imgsz
from yolocode.yolov8.utils.torch_utils import select_device
from concurrent.futures import ThreadPoolExecutor

class YOLOv8Thread(QThread):
    # 信号定义：输入图片、输出图片、消息文本、帧率、进度条、类别数量、目标数量、结果图片（字典）、结果表格（列表）
    send_input = Signal(np.ndarray)
    send_output = Signal(np.ndarray)
    send_msg = Signal(str)
    send_fps = Signal(str)  # 帧率fps
    send_progress = Signal(int)  # 进度条百分比
    send_class_num = Signal(int)  # 检测到的类别数
    send_target_num = Signal(int)  # 检测到的目标总数
    send_result_picture = Signal(dict)  # 结果图片（类别:数量字典）
    send_result_table = Signal(list)  # 结果表格（每行为类别和数目）

    def __init__(self):
        super(YOLOv8Thread, self).__init__()
        # YOLOSHOW前端相关参数
        self.current_model_name = None  # 当前使用的检测模型名称
        self.new_model_name = None      # 实时变更要使用的模型名称
        self.source = None              # 输入源（文件、文件夹、摄像头、流等）
        self.stop_dtc = True            # 是否停止检测
        self.is_continue = True         # 检测的暂停/继续开关
        self.save_res = False           # 是否保存检测结果
        self.iou_thres = 0.45           # IOU阈值
        self.conf_thres = 0.25          # 置信度阈值
        self.speed_thres = 10           # 检测速度延迟，单位ms
        self.labels_dict = {}           # 检测结果字典
        self.progress_value = 0         # 当前进度值
        self.res_status = False         # 检测结果状态
        self.parent_workpath = None     # 上级工作目录路径
        self.executor = ThreadPoolExecutor(max_workers=1)  # 只允许一个工作线程

        # YOLOv8相关参数
        self.model = None
        self.data = 'yolocode/yolov8/cfg/datasets/coco.yaml'  # 数据集配置
        self.imgsz = 640              # 输入图片的尺寸
        self.device = ''              # 推理设备(GPU/CPU)
        self.dataset = None
        self.task = 'detect'          # 任务类型（检测/分类等）
        self.dnn = False              # 是否使用OpenCV DNN后端
        self.half = False             # 是否使用FP16
        self.agnostic_nms = False     # NMS类别无关开关
        self.stream_buffer = False    # 视频流缓存
        self.crop_fraction = 1.0      # 裁剪比例
        self.done_warmup = False      # 模型是否已预热
        self.vid_path, self.vid_writerm, self.vid_cap = None, None, None  # 视频相关变量
        self.batch = None             # 当前批次数据
        self.batchsize = 1            # 批量大小
        self.project = 'runs/detect'  # 项目路径
        self.name = 'exp'             # 实验名
        self.exist_ok = False         # 是否覆盖已存在的实验目录
        self.vid_stride = 1           # 视频帧率提取步长
        self.max_det = 1000           # 最大检测目标数
        self.classes = None           # 指定检测类别，如 --class 0 或 --class 0 2 3
        self.line_thickness = 3       # 框线粗细
        self.results_picture = dict() # 结果图片的字典
        self.results_table = list()   # 结果表格的列表
        self.file_path = None         # 当前处理的文件路径
        self.callbacks = defaultdict(list, callbacks.default_callbacks)  # 默认回调函数设置
        callbacks.add_integration_callbacks(self)  # 初始集成回调

    def run(self):
        """
        线程主函数，控制从模型加载、输入源判断到检测流程主循环。
        """
        if not self.model:
            self.send_msg.emit("Loading model: {}".format(os.path.basename(self.new_model_name)))
            self.setup_model(self.new_model_name)
            self.used_model_name = self.new_model_name

        source = str(self.source)
        # 判断输入源类型（文件、文件夹、摄像头、网络流）
        if isinstance(IMG_FORMATS, str) or isinstance(IMG_FORMATS, tuple):
            self.is_file = Path(source).suffix[1:] in (IMG_FORMATS + VID_FORMATS)
        else:
            self.is_file = Path(source).suffix[1:] in (IMG_FORMATS | VID_FORMATS)
        self.is_url = source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
        self.webcam = source.isnumeric() or source.endswith(".streams") or (self.is_url and not self.is_file)
        self.screenshot = source.lower().startswith("screen")
        # 判断是否为文件夹（批量处理）
        self.is_folder = isinstance(self.source, list)
        # 保存结果时，创建结果目录
        if self.save_res:
            self.save_path = increment_path(Path(self.project) / self.name, exist_ok=self.exist_ok)
            self.save_path.mkdir(parents=True, exist_ok=True)

        # 文件夹模式批量处理，每个文件独立setup_source+detect
        if self.is_folder:
            for index, source in enumerate(self.source):
                is_folder_last = True if index + 1 == len(self.source) else False
                self.setup_source(source)
                self.detect(is_folder_last=is_folder_last)
        else:
            self.setup_source(source)
            self.detect()

    @torch.no_grad()
    def detect(self, is_folder_last=False):
        """
        检测主循环，负责数据读取、预处理、推理、结果整合与信号发送。
        :param is_folder_last: （文件夹批量处理时）是否为最后一个文件
        """
        # 第一次检测进行模型预热
        if not self.done_warmup:
            self.model.warmup(imgsz=(1 if self.model.pt or self.model.triton else self.dataset.bs, 3, *self.imgsz))
            self.done_warmup = True
        self.seen, self.windows, self.dt, self.batch = 0, [], (ops.Profile(), ops.Profile(), ops.Profile()), None
        datasets = iter(self.dataset)
        count = 0
        start_time = time.time()  # 用于计算帧率
        while True:
            if self.stop_dtc:
                # 若在文件夹模式但不是最后一个，提前退出
                if self.is_folder and not is_folder_last:
                    break
                self.send_msg.emit('Stop Detection')
                # --- 发送图片和表格检测结果 --- #
                self.send_result_picture.emit(self.results_picture)  # 发送每类数量
                for key, value in self.results_picture.items():
                    self.results_table.append([key, str(value)])
                self.results_picture = dict()
                self.send_result_table.emit(self.results_table)      # 发送表格形式
                self.results_table = list()
                # --- 释放数据读取资源 ---
                self.dataset.running = False   # 标记数据集终止
                # 关闭多线程reader
                if hasattr(self.dataset, 'threads'):
                    for thread in self.dataset.threads:
                        if thread.is_alive():
                            thread.join(timeout=1)  # 等待线程关闭
                # 释放cv2.VideoCapture对象
                if hasattr(self.dataset, 'caps'):
                    for cap in self.dataset.caps:
                        try:
                            cap.release()
                        except Exception as e:
                            LOGGER.warning(f"WARNING ⚠️ Could not release VideoCapture object: {e}")
                cv2.destroyAllWindows()
                # 释放opencv视频写出对象
                if isinstance(self.vid_writer[-1], cv2.VideoWriter):
                    self.vid_writer[-1].release()
                break
            # 检查模型是否发生更换需求
            if self.current_model_name != self.new_model_name:
                self.send_msg.emit('Loading Model: {}'.format(os.path.basename(self.new_model_name)))
                self.setup_model(self.new_model_name)
                self.current_model_name = self.new_model_name
            # 如果允许继续检测
            if self.is_continue:
                # 各种输入源的提示信息
                if self.is_file:
                    self.send_msg.emit("Detecting File: {}".format(os.path.basename(self.source)))
                elif self.webcam and not self.is_url:
                    self.send_msg.emit("Detecting Webcam: Camera_{}".format(self.source))
                elif self.is_folder:
                    self.send_msg.emit("Detecting Folder: {}".format(os.path.dirname(self.source[0])))
                elif self.is_url:
                    self.send_msg.emit("Detecting URL: {}".format(self.source))
                else:
                    self.send_msg.emit("Detecting: {}".format(self.source))
                self.batch = next(datasets)
                path, im0s, s = self.batch
                self.vid_cap = self.dataset.cap if self.dataset.mode == "video" else None
                # 发原始图片到UI界面
                self.send_input.emit(im0s if isinstance(im0s, np.ndarray) else im0s[0])
                count += 1
                percent = 0  # 进度条百分比
                # 进度条/进度百分比信号处理
                if self.vid_cap:
                    if self.vid_cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:
                        percent = int(count / self.vid_cap.get(cv2.CAP_PROP_FRAME_COUNT) * self.progress_value)
                        self.send_progress.emit(percent)
                    else:
                        percent = 100
                        self.send_progress.emit(percent)
                else:
                    percent = self.progress_value
                # 每5帧更新一次fps
                if count % 5 == 0 and count >= 5:
                    self.send_fps.emit(str(int(5 / (time.time() - start_time))))
                    start_time = time.time()
                # 预处理（归一化、resize及色彩转换等）
                with self.dt[0]:
                    im = self.preprocess(im0s)
                # 推理，神经网络前向
                with self.dt[1]:
                    preds = self.inference(im)
                # 后处理（nms、框坐标还原、生成结果对象）
                with self.dt[2]:
                    self.results = self.postprocess(preds, im, im0s)
                # 针对batch内每张图统计
                n = len(im0s)
                for i in range(n):
                    self.seen += 1
                    # 记录三阶段处理耗时
                    self.results[i].speed = {
                        "preprocess": self.dt[0].dt * 1e3 / n,
                        "inference": self.dt[1].dt * 1e3 / n,
                        "postprocess": self.dt[2].dt * 1e3 / n,
                    }
                    p, im0 = path[i], None if self.source_type.tensor else im0s[i].copy()
                    self.file_path = p = Path(p)

                    label_str = self.write_results(i, self.results, (p, im, im0))  # 输出结果字符串
                    # label_str示例："1 person,2 car,"

                    # labels和nums结果统计
                    class_nums = 0
                    target_nums = 0
                    self.labels_dict = {}
                    if 'no detections' in label_str:
                        pass  # 没有检测目标略过
                    else:
                        # 解析每种类别的数量字符串
                        for each_target in label_str.split(',')[:-1]:
                            num_labelname = list(each_target.split(' '))
                            nums = 0
                            label_name = ""
                            for each in range(len(num_labelname)):
                                if num_labelname[each].isdigit() and each != len(num_labelname) - 1:
                                    nums = num_labelname[each]
                                elif len(num_labelname[each]):
                                    label_name += num_labelname[each] + " "
                            target_nums += int(nums)
                            class_nums += 1
                            if label_name in self.labels_dict:
                                self.labels_dict[label_name] += int(nums)
                            else:  # 新类别
                                self.labels_dict[label_name] = int(nums)

                    # 发送检测结果到界面信号
                    self.send_output.emit(self.plotted_img)  # 检后图片
                    self.send_class_num.emit(class_nums)     # 类别数
                    self.send_target_num.emit(target_nums)   # 总目标数
                    self.results_picture = self.labels_dict  # 当前帧结果

                    # 保存结果到文件
                    if self.save_res:
                        save_path = str(self.save_path / p.name)  # 保存图片/视频路径
                        self.res_path = self.save_preds(self.vid_cap, i, save_path)

                    # 控制处理速度
                    if self.speed_thres != 0:
                        time.sleep(self.speed_thres / 1000)  # 毫秒级延迟

                # 文件夹模式判定是不是要进入下一个文件或跳出
                if self.is_folder and not is_folder_last:
                    # 如果当前是视频，且尚未结束，继续检测
                    if self.file_path and self.file_path.suffix[1:] in VID_FORMATS and percent != self.progress_value:
                        continue
                    break

                # 检测流程结束收尾
                if percent == self.progress_value and not self.webcam:
                    self.send_progress.emit(0)
                    self.send_msg.emit('Finish Detection')
                    # --- 发检测汇总 ---
                    self.send_result_picture.emit(self.results_picture)
                    for key, value in self.results_picture.items():
                        self.results_table.append([key, str(value)])
                    self.results_picture = dict()
                    self.send_result_table.emit(self.results_table)
                    self.results_table = list()
                    # 结果状态flag
                    self.res_status = True
                    # 视频采集对象释放
                    if self.vid_cap is not None:
                        self.vid_cap.release()
                    # 视频写出对象释放
                    if isinstance(self.vid_writer[-1], cv2.VideoWriter):
                        self.vid_writer[-1].release()
                    break

    def setup_model(self, model, verbose=True):
        """
        加载初始化YOLO模型，并设置评估模式。
        :param model: 模型权重路径或文件
        :param verbose: 是否输出详细信息
        """
        self.model = AutoBackend(
            weights=model or self.model,
            device=select_device(self.device, verbose=verbose),
            dnn=self.dnn,
            data=self.data,
            fp16=self.half,
            fuse=True,
            verbose=verbose,
        )

        self.device = self.model.device  # 更新设备
        self.half = self.model.fp16      # 更新半精度
        self.model.eval()                # 设为推理模式

    def setup_source(self, source):
        """
        根据输入源配置数据集与推理模式。
        :param source: 输入源（文件、文件夹、流等）
        """
        # 检查图片尺寸，若小于某阈值自动调整
        self.imgsz = check_imgsz(self.imgsz, stride=self.model.stride, min_dim=2)
        # 分类任务获取transforms，否则None
        self.transforms = (
            getattr(
                self.model.model,
                "transforms",
                classify_transforms(self.imgsz[0], crop_fraction=self.crop_fraction),
            )
            if self.task == "classify"
            else None
        )
        # 构造数据集对象
        self.dataset = load_inference_source(
            source=source,
            batch=self.batchsize,
            vid_stride=self.vid_stride,
            buffer=self.stream_buffer,
        )
        self.source_type = self.dataset.source_type
        # 大批量图片/视频等发出警告
        if not getattr(self, "stream", True) and (
                self.source_type.stream
                or self.source_type.screenshot
                or len(self.dataset) > 1000
                or any(getattr(self.dataset, "video_flag", [False]))
        ):
            LOGGER.warning(STREAM_WARNING)
        # 初始化视频帧写入缓存
        self.vid_path = [None] * self.dataset.bs
        self.vid_writer = [None] * self.dataset.bs
        self.vid_frame = [None] * self.dataset.bs

    def postprocess(self, preds, img, orig_imgs):
        """
        后处理：NMS去重、框坐标还原，生成每张图片的Results对象。
        :param preds: 原始模型输出
        :param img: 输入图像Tensor
        :param orig_imgs: 输入的原始图像（列表或Tensor）
        :return: List[Results]
        """
        preds = ops.non_max_suppression(
            preds,
            self.conf_thres,
            self.iou_thres,
            agnostic=self.agnostic_nms,
            max_det=self.max_det,
            classes=self.classes,
        )

        # 若输入为Tensor，转numpy list
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)

        results = []
        for i, pred in enumerate(preds):
            orig_img = orig_imgs[i]
            # 框坐标反变换：把预处理后网络输出的框映射回原图
            pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
            img_path = self.batch[0][i]
            results.append(Results(orig_img, path=img_path, names=self.model.names, boxes=pred))
        return results

    def preprocess(self, im):
        """
        检测前的预处理：BGR转RGB, 大小变换, (HWC,B)到(BCHW)等。
        :param im: torch.Tensor 或 List(np.ndarray)，BCHW 或 [(HWC)xB]
        :return: torch.Tensor  (B,3,H,W)
        """
        not_tensor = not isinstance(im, torch.Tensor)
        if not_tensor:
            im = np.stack(self.pre_transform(im))
            im = im[..., ::-1].transpose((0, 3, 1, 2))  # BGR转RGB, (N,H,W,3)到(N,3,H,W)
            im = np.ascontiguousarray(im)  # 内存连续
            im = torch.from_numpy(im)

        im = im.to(self.device)
        im = im.half() if self.model.fp16 else im.float()  # 转为float16/float32
        if not_tensor:
            im /= 255  # 0-255 归一化到 0.0-1.0
        return im

    def inference(self, im, *args, **kwargs):
        """
        用当前模型对图像Tensor进行推理。
        :param im: 图像Tensor
        :return: 网络输出
        """
        return self.model(im, augment=False, visualize=False, embed=False, *args, **kwargs)

    def pre_transform(self, im):
        """
        推理前图像resize+padding到指定size（LetterBox），支持多图batch。
        :param im: List[np.ndarray]，(H,W,3)
        :return: List[np.ndarray]，变换后图片
        """
        same_shapes = all(x.shape == im[0].shape for x in im)  # 判断batch内shape一致
        letterbox = LetterBox(self.imgsz, auto=same_shapes and self.model.pt, stride=self.model.stride)
        return [letterbox(image=x) for x in im]

    def save_preds(self, vid_cap, idx, save_path):
        """
        保存当前帧检测结果到图片或视频文件。
        :param vid_cap: cv2.VideoCapture对象（视频输入时有效）
        :param idx: 当前批次索引
        :param save_path: 目标文件路径
        :return: 实际保存路径
        """
        im0 = self.plotted_img
        suffix, fourcc = (".mp4", "avc1") if MACOS else (".avi", "WMV2") if WINDOWS else (".avi", "MJPG")
        # 静态图片模式直接写文件
        if self.dataset.mode == "image":
            cv2.imwrite(save_path, im0)
            return save_path
        else:  # 'video' or 'stream'模式，写视频帧
            if self.vid_path[idx] != save_path:  # 新文件先初始化写对象
                self.vid_path[idx] = save_path
                if isinstance(self.vid_writer[idx], cv2.VideoWriter):
                    self.vid_writer[idx].release()  # 释放之前的writer
                if vid_cap:  # 视频输入
                    fps = int(vid_cap.get(cv2.CAP_PROP_FPS))  # 视频fps
                    w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                else:  # 流输入（默认参数）
                    fps, w, h = 30, im0.shape[1], im0.shape[0]
                self.vid_writer[idx] = cv2.VideoWriter(
                    str(Path(save_path).with_suffix(suffix)), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h)
                )
            # 写入一帧
            self.vid_writer[idx].write(im0)
            return str(Path(save_path).with_suffix(suffix))

    def write_results(self, idx, results, batch):
        """
        可视化绘制+格式化检测输出字符串（如'3 person,2 car,'等）
        :param idx: 批内第几张
        :param results: 当前batch检测结果
        :param batch: (p, im, im0)  p-图片路径; im-推理前; im0-原始图
        :return: 检测结果文本
        """
        p, im, _ = batch
        log_string = ""
        if len(im.shape) == 3:
            im = im[None]  # 强制加batch维
        self.data_path = p
        result = results[idx]
        log_string += result.verbose()  # 生成如'3 person,2 car,'格式字符串
        result = results[idx]
        # 绘制检测结果到图片(BBox/标签/置信度等)
        plot_args = {
            "line_width": self.line_thickness,
            "boxes": True,
            "conf": True,
            "labels": True,
        }
        self.plotted_img = result.plot(**plot_args)
        return log_string
