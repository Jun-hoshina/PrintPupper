import tkinter as tk
from tkinter import ttk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.animation as animation
import nidaqmx
from nidaqmx.constants import TerminalConfiguration, Edge, TriggerType, AcquisitionType
from nidaqmx.stream_readers import AnalogMultiChannelReader
import time
import datetime
from concurrent.futures import ThreadPoolExecutor
import os

# 追加するのは難しい機能 
# 測定する端子を選択できるようにしたい
# 読み取れるチャンネルの数を変化できるようにしたい

# 分からないこと
# トリガーが入ったタイミングが分かるようにしたいができるのか
# 出来れば読み取るプログラムは一つに統一して，読み取っている間もデータを取得して表示できるようにしたいができるのか
# 測定を開始すると自動で止まるようになってる？
# 時間がたつと動作がもっさりする？

# 後ででやること プログラムの見やすさの問題
# read_dataとかの横ベクトルを縦ベクトルに統一して見やすくしたい
# 保存と，グラフの所で，同じ変数が使われているのでそれを修正したい
# blitをtrueにすると早くなるらしいが、そうするとエラーが出る
# entryに値を入れるときに、textvariableなのかinsetなのか統一する

#プログラムの理想としては
# ユーザーから操作される変数はクラスの関数内のローカル変数にして、イベントに応じた関数を用意してその中でクラス内の変数を操作すればよいのかも
# 機械で読み取った値を表示するときや、計算した後の結果を表示するときは、クラスの変数にして表示するといいかも
# ローカルからクラス内の変数に移し替えるときに、変数の名前がlocalとかがついて外れるようにするといいかも
class Application(tk.Frame):
    def __init__(self, master=None):
        super().__init__(master)
        self.master = master
        self.master.title('Load-Cell')
        self.master.geometry("1280x450")
        thread = ThreadPoolExecutor(max_workers=12)
        thread.submit(self.calib_MX)
        thread.submit(self.six_DOF)
        thread.submit(self.show_time)
        thread.submit(self.create_widgets)
        thread.submit(self.select_device)
        thread.submit(self.xy_range)

    def create_widgets(self):
        #ウィジェットを作成する
        self.button()
        self.calib_MX()
        self.measurement_mode()
        # self.active_channel()
        self.sample_param()
        
        
    def calib_MX(self):
        def command(event):
            typeof_calib = event.widget.get()
            if typeof_calib=="Raw":
                self.calib_matrix=np.array([[1,0,0,0,0,0],
                                            [0,1,0,0,0,0],
                                           [0,0,1,0,0,0],
                                           [0,0,0,1,0,0],
                                           [0,0,0,0,1,0],
                                           [0,0,0,0,0,1]], dtype=float)
            elif typeof_calib=="Lep2101027":
                self.calib_matrix=np.array([[0.206201954,   -0.504331675,   -0.260296554,   5.331810259,    -5.225536698,   0.090358067],
                                            [-0.258660036,  -0.044748075,   0.622681432,    -3.015389845,   -2.971956903,   6.060854473],
                                            [5.553601958,   4.046248638,    4.725777051,    0.009194519,    -0.164659155,   0.032787097],
                                            [0.037842939,   -0.030559305,   0.001037713,    0.000259504,    0.001423615,    -0.000645485],
                                            [-0.023552947,  -0.017770216,   0.037445693,    0.000724959,    -0.000159297,   0.000666172],
                                            [0.002294708,	-0.00320031,	-0.002570364,	-0.019682271,	-0.02035502,	-0.019305733]], dtype=float)

            elif typeof_calib=="Lep2409064":
                self.calib_matrix=np.array([[0.120583345, 0.658942643, 0.188128116, -5.104118895, 5.355217428, -0.096202009],
                                            [-0.194554063, 0.446668139, 0.124059058, 2.78926467, 3.12259712, -5.871257706],
                                            [-4.349985192, -4.303285782, -4.36731243, 0.017623309, -0.106818425, 0.136941761],
                                            [-0.030133457, 0.030377315, -0.000061229, -0.000059287, 0.000624642, -0.000236372],
                                            [0.018238069, 0.017081745, -0.034632933, -0.000099829, 0.000383712, 0.000908722],
                                            [-0.001476571, 0.002486656, -0.000128654, 0.019902322, 0.019702241, 0.019301845]], dtype=float)
                
            elif typeof_calib=="USLG25":
                self.calib_matrix=np.array([[0.00581, -0.00003, -0.00001, 0.0, 0.0, 0.0],
                                            [-0.00001, 0.00570, 0.00007, 0.0, 0.0, 0.0],
                                            [-0.00019, 0.00011, 0.01138, 0.0, 0.0, 0.0],
                                            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                                            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                                            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=float)

            elif typeof_calib=="Nano17":
                self.calib_matrix=np.array([[-0.00249, 0.04163, 0.00244, -0.80554, -0.01965, 0.84016],
                                           [-0.01807, 0.94519, 0.00545, -0.41981, 0.00713, -0.52822],
                                           [0.94097, 0.05422, 0.92080, -0.00230, 0.94561, 0.01397],
                                           [-0.37035, 5.79431, 5.11971, -2.60166, -5.21666, -3.31419],
                                           [-5.91054, -0.59179, 2.62901, 4.92964, 3.47140, -5.10727],
                                           [-0.04864, 3.49373, -0.01343, 3.17534, -0.10659, 3.72886]], dtype=float)
            else:
                print("error")

        self.calib_matrix=np.eye(6) #最初はイベントが発生しないから初期値を決める必要がある
        combobox_label = tk.Label(self.master, text="matrix", bg='white')
        combobox_label.place(relx=0.61, rely=0.35)
        combobox = ttk.Combobox(self.master, values=('Raw','Lep2101027','Lep2409064','USLG25','Nano17'), style="office.TCombobox", width=10, state='readonly')
        combobox.set('Raw')
        combobox.bind('<<ComboboxSelected>>', command)
        combobox.place(relx=0.67, rely=0.35)

    def measurement_mode(self):
        def command(event):
            typeof_mode = event.widget.get()
            if typeof_mode=="DIFF":
                self.mode=TerminalConfiguration.DIFF
            elif typeof_mode=="NRSE":
                self.mode=TerminalConfiguration.NRSE
            elif typeof_mode=="RSE":
                self.mode=TerminalConfiguration.RSE
            else:
                print("error")

        self.mode=self.mode=TerminalConfiguration.DIFF
        combobox_label = tk.Label(self.master, text="mode", bg='white')
        combobox_label.place(relx=0.61, rely=0.40)
        combobox = ttk.Combobox(self.master, values=('DIFF','NRSE', 'RSE'), style="office.TCombobox", width=10, state='readonly')
        combobox.set('DIFF')
        combobox.bind('<<ComboboxSelected>>', command)
        combobox.place(relx=0.67, rely=0.40)

    def sample_param(self):
        # 読み取り周波数や、保存場所などを決めるボタンの仕様
        # 位置の変数
        x_val=0.76
        x_interval = 0.09
        y_val = 0.10
        y_interval = 0.05
        #計測時間
        time_label = tk.Label(text="Measurement Time", bg='white')
        time_label.place(relx=x_val, rely=y_val)
        self.Ms_time = tk.Entry(self.master, width=20)
        self.Ms_time.insert(0, "3")
        self.Ms_time.place(relx = x_val+x_interval, rely = y_val)
        #読み取り周波数
        sample_freq_label = tk.Label(self.master, text="Frequency", bg='white')
        sample_freq_label.place(relx=x_val, rely=y_val+y_interval)
        self.sample_freq = tk.Entry(self.master, width=20)
        self.sample_freq.insert(0, '2000')
        self.sample_freq.place(relx=x_val+x_interval,rely=y_val+y_interval)     
        # 保存するディレクトリの指定
        save_directry_label = tk.Label(self.master, text="Save directry", bg='white')
        save_directry_label.place(relx=x_val, rely=y_val+y_interval*2)
        self.dir_name = tk.StringVar(value=os.getcwd())
        save_directry = tk.Entry(master = self.master, textvariable = self.dir_name, width = 30)
        # self.dir_name.set(os.getcwd())
        save_directry.place(relx=x_val+x_interval, rely=y_val+y_interval*2)
        def file_open():
            Path = tk.filedialog.askdirectory(initialdir=os.getcwd(), title='select directory', mustexist = True)
            if Path!="":
                self.dir_name.set(Path)
        self.dialog_button = tk.Button(self.master, text='Choose Directory...', command=file_open, width=20)
        self.dialog_button.place(relx=x_val+x_interval, rely=y_val+y_interval*3)
        # 保存するファイルの名前の指定
        save_name_label = tk.Label(master=self.master, text="Save name", bg='white')
        save_name_label.place(relx=x_val, rely=y_val+y_interval*4)
        self.save_name = tk.Entry(master=self.master, width=20)
        self.save_name.insert(0, "test")
        self.save_name.place(relx=x_val+x_interval, rely=y_val+y_interval*4)
        # アクティブになっているチャンネル
        active_chans_label = tk.Label(self.master, text="Active trigger", bg='white')
        active_chans_label.place(relx=x_val, rely=y_val+y_interval*5)
        self.active_chans = ttk.Combobox(self.master, values=('/PFI0', '/PFI1', '/PFI2', '/PFI3', '/PFI4', '/PFI5', '/PFI6', '/PFI7'), style="office.TCombobox", width=10, state='readonly')
        self.active_chans.set('/PFI0')
        self.active_chans.place(relx=x_val+x_interval, rely=y_val+y_interval*5)

    def _quit(self):
        # quitの機能
        self.master.quit()
        self.master.destroy()

    def _trigger(self):
        # トリガボタンの機能
        if self.triger_button.config('text')[-1] == 'Trigger ON':
            self.triger_button.config(text='Trigger OFF')
            self.triger_button.config(background="gray")
        else:
            self.triger_button.config(text='Trigger ON')
            self.triger_button.config(background="blue")

    def _reset(self):
        # リセットボタンの機能
        self.Reset_button["state"] = tk.DISABLED
        self.current_data=self.read_data_proofed
        self.Reset_button["state"] = tk.NORMAL
        
    def button(self):
        # trigger、save、quit、resetボタンの配置と機能をセットにする
        # resetボタン
        self.Reset_button = tk.Button(master=self.master, text="Reset", width=12, command=self._reset, height=2, bg="gray", fg='Green', font=('', 20, 'bold'), repeatdelay=250)
        self.Reset_button.place(relx=0.61, rely=0.76)        
        # saveボタン
        self.save_button = tk.Button(master=self.master, text="Save", command=self.save_daq_data, width=12, height=2, bg='gray', fg='Blue', font=('', 20, 'bold'))
        self.save_button.place(relx=0.8, rely=0.50)
        # triggerボタン
        self.triger_button = tk.Button(master=self.master, text="Trigger OFF", command=self._trigger, width=12, height=1, bg='gray', fg='Yellow', font=('', 10, 'bold'))
        self.triger_button.place(relx=0.8, rely=0.50)
        # quitボタン
        self.quit_button = tk.Button(master=self.master, text="Quit", command=self._quit, width=12, height=2, bg='red', fg='white', font=('', 20, 'bold'))
        self.quit_button.place(relx=0.8, rely=0.76)
        self.Reset_button["state"] = tk.DISABLED
        self.save_button["state"] = tk.DISABLED
        self.triger_button["state"] = tk.DISABLED
        self.quit_button["state"] = tk.DISABLED

    def show_time(self):
        def update_time():
            current_time = datetime.datetime.now().strftime('%Y/%m/%d %H:%M:%S')
            clock_label.config(text=current_time)
            clock_label.after(1000, self.show_time)        
        clock_label=tk.Label(self.master, font= "10", width=20, bg='white')
        clock_label.place(relx=0.83, rely = 0)
        update_time()

    def xy_range(self): 
        def callback(event):
            self.time_range=float(event.widget.get())

        past_time_range = tk.Label(self.master, text="Time range", bg='white')
        past_time_range.place(relx=0.61, rely=0.45)         
        past_time_range_value = tk.StringVar(value=10)
        x_range = tk.Entry(self.master,  width=10, textvariable=past_time_range_value)
        x_range.bind("<FocusOut>",callback)
        x_range.place(relx=0.67, rely = 0.45) 
        self.time_range=float(past_time_range_value.get())

        def force_check():
            self.force_auto_check=int(force_check_value.get())
            if self.force_auto_check==0:
                force_min["state"] = tk.NORMAL
                force_max["state"] = tk.NORMAL

            else: 
                force_min["state"] = tk.DISABLED
                force_max["state"] = tk.DISABLED
        
        def moment_check():
            self.moment_auto_check=int(moment_check_value.get())
            if self.moment_auto_check==0:
                moment_min["state"] = tk.NORMAL
                moment_max["state"] = tk.NORMAL

            else: 
                moment_min["state"] = tk.DISABLED
                moment_max["state"] = tk.DISABLED
        def force_min_fn(event):
            self.force_min_val=float(event.widget.get())
        def force_max_fn(event):
            self.force_max_val=float(event.widget.get())
        def moment_min_fn(event):
            self.moment_min_val=float(event.widget.get())
        def moment_max_fn(event):
            self.moment_max_val=float(event.widget.get())

        y_range = tk.Label(self.master, text="Y range", bg='white',relief=tk.SOLID, bd=1,anchor=tk.W)
        y_range.place(relx=0.61, rely = 0.50, relwidth=0.05, relheight=0.05)
        min_str = tk.Label(self.master, text="Min", bg='white',relief=tk.SOLID, bd=1,anchor=tk.W)
        min_str.place(relx=0.66, rely = 0.50, relwidth=0.05, relheight=0.05)
        max_str = tk.Label(self.master, text="Max", bg='white',relief=tk.SOLID, bd=1,anchor=tk.W)
        max_str.place(relx=0.71, rely = 0.50, relwidth=0.05, relheight=0.05)
        force_str = tk.Label(self.master, text="force", bg='white',relief=tk.SOLID, bd=1,anchor=tk.W)
        force_str.place(relx=0.61, rely = 0.55, relwidth=0.05, relheight=0.1)
        moment_str = tk.Label(self.master, text="moment", bg='white',relief=tk.SOLID, bd=1,anchor=tk.W)
        moment_str.place(relx=0.61, rely = 0.65, relwidth=0.05, relheight=0.1)
        force_check_value = tk.BooleanVar(value = True)  # 初期値を設定する場合
        force_check = tk.Checkbutton(self.master, text = "Auto", command = force_check, variable = force_check_value)
        force_check.place(relx=0.66, rely = 0.60, relwidth=0.10, relheight=0.05)
        moment_check_value = tk.BooleanVar(value = True)  # 初期値を設定する場合
        moment_check = tk.Checkbutton(self.master, text = "Auto", command = moment_check, variable = moment_check_value)
        moment_check.place(relx=0.66, rely = 0.70, relwidth=0.10, relheight=0.05)
        force_min_value = tk.StringVar(value=0)
        force_min = tk.Entry(self.master,  width=10, textvariable=force_min_value,state="disabled")
        force_min.bind("<FocusOut>",force_min_fn)
        force_min.place(relx=0.66, rely = 0.55)
        force_max_value = tk.StringVar(value=5)
        force_max = tk.Entry(self.master,  width=10, textvariable=force_max_value,state="disabled")
        force_max.bind("<FocusOut>",force_max_fn)
        force_max.place(relx=0.71, rely = 0.55)
        moment_min_value = tk.StringVar(value=0)
        moment_min = tk.Entry(self.master,  width=10, textvariable=moment_min_value,state="disabled")
        moment_min.bind("<FocusOut>",moment_min_fn)
        moment_min.place(relx=0.66, rely = 0.65)  
        moment_max_value = tk.StringVar(value=5)
        moment_max = tk.Entry(self.master,  width=10, textvariable=moment_max_value,state="disabled")
        moment_max.bind("<FocusOut>",moment_max_fn)
        moment_max.place(relx=0.71, rely = 0.65)
        self.force_auto_check=int(force_check_value.get())
        self.moment_auto_check=int(moment_check_value.get())
        self.force_min_val=float(force_min_value.get())
        self.force_max_val=float(force_max_value.get())
        self.moment_min_val=float(moment_min_value.get())
        self.moment_max_val=float(moment_max_value.get())


    def six_DOF(self):
        #力、モーメントの値を表示するボタンの仕様
        Fx_label = tk.Label(text="Fx", bg='white')
        Fy_label = tk.Label(text="Fy", bg='white')
        Fz_label = tk.Label(text="Fz", bg='white')
        Mx_label = tk.Label(text="Mx", bg='white')
        My_label = tk.Label(text="My", bg='white')
        Mz_label = tk.Label(text="Mz", bg='white')
        self.Fx = tk.StringVar()
        self.Fy = tk.StringVar()
        self.Fz = tk.StringVar()
        self.Mx = tk.StringVar()
        self.My = tk.StringVar()
        self.Mz = tk.StringVar()
        Fx_entry = tk.Entry(master=self.master, width=10, textvariable=self.Fx)
        Fy_entry = tk.Entry(master=self.master, width=10, textvariable=self.Fy)
        Fz_entry = tk.Entry(master=self.master, width=10, textvariable=self.Fz)
        Mx_entry = tk.Entry(master=self.master, width=10, textvariable=self.Mx)
        My_entry = tk.Entry(master=self.master, width=10, textvariable=self.My)
        Mz_entry = tk.Entry(master=self.master, width=10, textvariable=self.Mz)
        # 位置の変数
        x=0.62
        x_label=0.60
        interval = 0.05
        y=0.05
        # 場所の指定
        Fx_label.place(relx=x_label, rely=y)
        Fy_label.place(relx=x_label, rely=y+interval)
        Fz_label.place(relx=x_label, rely=y+interval*2)
        Mx_label.place(relx=x_label, rely=y+interval*3)
        My_label.place(relx=x_label, rely=y+interval*4)
        Mz_label.place(relx=x_label, rely=y+interval*5)
        Fx_entry.place(relx=x, rely=y)
        Fy_entry.place(relx=x, rely=y+interval)
        Fz_entry.place(relx=x, rely=y+interval*2)
        Mx_entry.place(relx=x, rely=y+interval*3)
        My_entry.place(relx=x, rely=y+interval*4)
        Mz_entry.place(relx=x, rely=y+interval*5)

    def animate(self, i):
        with nidaqmx.Task() as task:
            #read_onesampleを使っている
            task.ai_channels.add_ai_voltage_chan(self.device_name+"/ai0:5",terminal_config=self.mode, min_val=-10.0, max_val=10.0)
            task.timing.cfg_samp_clk_timing(1000, sample_mode=AcquisitionType.CONTINUOUS)
            self.read_data = np.zeros([6], dtype=float)
            self.ai = AnalogMultiChannelReader(task.in_stream)
            self.ai.read_one_sample(self.read_data)
        # 校正行列の掛け算とリセットの値の引き算
        self.read_data_proofed = np.dot(self.calib_matrix,self.read_data)
        self.reseted_data = self.read_data_proofed-self.current_data

        # 横軸を時間にするための処理
        self.old_time=self.current_time
        self.current_time=time.perf_counter()
        self.dt = self.current_time-self.old_time
        self.time_seq=self.time_seq-self.dt
        self.time_seq=np.append(self.time_seq,0)
        
        # グラフ用にデータを記録しておく
        # 指定された時間に達していなかったら配列に追加して，超過していたら次の処理を行う
        # 初期値は空の配列でOKでfigure_writeで行う，limだけ変えられるように調整する
        if np.abs(self.time_seq[0])<self.time_range:
            self.read_datas=np.append(self.read_datas,[self.reseted_data],axis=0)
        else:
            self.time_seq=self.time_seq[1:]
            self.read_datas=np.append(self.read_datas[1:], [self.reseted_data], axis=0) #配列数が変わらないように操作(FIFO)
        
        # グラフにする際のデータのｙ軸の上限下限値を決める
        # autoとマニュアルのボタンを作製して，そのどちらになっているかをif文で判別する
        if self.force_auto_check:
            self.force_min = round(self.read_datas[:, 0:3].min(), 4)
            self.force_max = round(self.read_datas[:, 0:3].max(), 4)
        else:
            self.force_min = self.force_min_val
            self.force_max = self.force_max_val
        if self.moment_auto_check:
            self.moment_min = round(self.read_datas[:, 3:6].min(), 4)
            self.moment_max = round(self.read_datas[:, 3:6].max(), 4)
        else:
            self.moment_min = self.moment_min_val
            self.moment_max = self.moment_max_val
        # 上限下限に余白を設ける
        force_lim=(self.force_max-self.force_min)/10+0.0001
        moment_lim=(self.moment_max-self.moment_min)/10+0.0001
        self.axis[0].set_ylim([self.force_min-force_lim, self.force_max+force_lim])
        self.axis[1].set_ylim([self.moment_min-moment_lim, self.moment_max+moment_lim])
        # ｙ軸の刻み幅を決める
        # forceax = np.linspace(self.force_min, self.force_max, 3, dtype=float)
        # momentax = np.linspace(self.moment_min, self.moment_max, 3, dtype=float)
        forceax = np.linspace(self.force_min-force_lim, self.force_max+force_lim, 3, dtype=float)
        momentax = np.linspace(self.moment_min-moment_lim, self.moment_max+moment_lim, 3, dtype=float)
        for i in range(len(forceax)):
            forceax[i] = round(forceax[i], 3)
        for i in range(len(momentax)):
            momentax[i] = round(momentax[i], 3)
        self.axis[0].set_yticks(forceax)
        self.axis[1].set_yticks(momentax)
        self.axis[0].set_yticklabels(forceax)
        self.axis[1].set_yticklabels(momentax)

        self.axis[0].set_xlim([-self.time_range,0])
        self.axis[1].set_xlim([-self.time_range,0])

        # プロットするデータの範囲を決めている(x軸)
        self.line_fx.set_xdata(self.time_seq)
        self.line_fy.set_xdata(self.time_seq)
        self.line_fz.set_xdata(self.time_seq)
        self.line_mx.set_xdata(self.time_seq)
        self.line_my.set_xdata(self.time_seq)
        self.line_mz.set_xdata(self.time_seq)
        # プロットするデータの範囲を決めている(y軸)
        self.line_fx.set_ydata(self.read_datas[:,0])
        self.line_fy.set_ydata(self.read_datas[:,1])
        self.line_fz.set_ydata(self.read_datas[:,2])
        self.line_mx.set_ydata(self.read_datas[:,3])
        self.line_my.set_ydata(self.read_datas[:,4])
        self.line_mz.set_ydata(self.read_datas[:,5])
        # # 力、モーメントの値を記入
        self.Fx.set(round(self.reseted_data[0], 4))
        self.Fy.set(round(self.reseted_data[1], 4))
        self.Fz.set(round(self.reseted_data[2], 4))
        self.Mx.set(round(self.reseted_data[3], 4))
        self.My.set(round(self.reseted_data[4], 4))
        self.Mz.set(round(self.reseted_data[5], 4))
        return 

    def select_device(self):
        def decide_name():
            # なんかPFI0を指定するときにスラッシュをつけるのがとても大事だった
            self.device_name = "/" + combobox.get()
            self.Reset_button["state"] = tk.NORMAL
            self.save_button["state"] = tk.NORMAL
            self.triger_button["state"] = tk.NORMAL
            self.quit_button["state"] = tk.NORMAL
            self.figure_write()
            label.destroy()
            combobox.destroy()
            button_device.destroy()

        def reload_device():
            system = nidaqmx.system.System.local()
            devices=[]
            for device in system.devices:
                devices.append(device._name)
            combobox.configure(values=devices)

        label = tk.Label(self.master, text="ai:0,1,2 for Force \nai:3,4,5 for Moment\n\nSelect your device\n(Confirm NI MAX)", width=18, height=6, bg="white", fg='red', font=('', 16, 'bold'))
        label.place(relx=0.2, rely=0.05)

        system = nidaqmx.system.System.local()
        devices=[]
        while len(devices)==0: #ホットプラグに対応させるため、while分を追加　ただ、時間が経ってからでないと正しい名前が表示されない
            for device in system.devices:
                devices.append(device._name)
        print(devices)
        print("#")
        combobox = ttk.Combobox(self.master, values=devices, width=18, height=2, font=('', 16, 'bold'),postcommand=reload_device)
        combobox.set(devices[0])
        combobox.place(relx=0.2, rely=0.40)
        button_device = tk.Button(self.master, text="OK", command=decide_name, width=18, height=4, bg="gray", fg='Green', font=('', 16, 'bold'))
        button_device.place(relx=0.2, rely=0.50)
        return

    def figure_write(self):
        # self.time_range=10
        # self.time_range=int(self.x_range.get())
        # self.time_range=int(self.value)
        plt.rcParams['xtick.direction'] = 'in'
        plt.rcParams['ytick.direction'] = 'in'
        self.fig, self.axis = plt.subplots(nrows=2, ncols=1, sharex=True, figsize=(7.5, 4.5))
        self.fig.subplots_adjust(left=0.1, right=0.85, hspace=3.0) #グラフ間の隙間を調整
        self.canvas=FigureCanvasTkAgg(self.fig, self.master)
        self.canvas.get_tk_widget().place(relx=0.01, rely=0)
        self.read_datas = np.empty((0,6))
        self.current_data=np.array([0, 0, 0, 0, 0, 0])
        self.time_seq = np.array([])
        # ここでplotからself.line_fxとかを取り出している
        self.line_width = 1
        self.line_fx, = self.axis[0].plot([], [], label="Fx", linewidth=self.line_width, color=[1,0,0])
        self.line_fy, = self.axis[0].plot([], [], label="Fy", linewidth=self.line_width, color=[0,0,1])
        self.line_fz, = self.axis[0].plot([], [], label="Fz", linewidth=self.line_width, color=[0,0.6,0])
        self.line_mx, = self.axis[1].plot([], [], label="Mx", linewidth=self.line_width, color=[1,0,0])
        self.line_my, = self.axis[1].plot([], [], label="My", linewidth=self.line_width, color=[0,0,1])
        self.line_mz, = self.axis[1].plot([], [], label="Mz", linewidth=self.line_width, color=[0,0.6,0])
        self.axis[0].set_ylabel("Force [N]")
        self.axis[1].set_ylabel("Moment [Nm]")
        self.axis[1].set_xlabel("Time [s]")
        self.axis[0].legend(bbox_to_anchor=(1.05, 0.9), loc='upper left', borderaxespad=-1, edgecolor='k', fancybox=False)
        self.axis[1].legend(bbox_to_anchor=(1.05, 0.9), loc='upper left', borderaxespad=-1, edgecolor='k', fancybox=False)
        self.fig.tight_layout()
        self.current_time=0
        self.ani = animation.FuncAnimation(self.fig, self.animate, interval=3, blit=False, cache_frame_data=False)
        # blitをtrueにすると早くなるらしいが、そうするとエラーが出る
        # self.ani = animation.FuncAnimation(self.fig, self.animate, interval=3, blit=True, cache_frame_data=False)

        # self.ani = animation.FuncAnimation(self.fig, self.animate, interval=3, init_func=self.figure_init, blit=False,cache_frame_data=False)

    def save_daq_data(self):
        # データを保存するときのためのプログラム
        # read_many_sampleを使っている
        time=np.arange(0,int(self.Ms_time.get()),1/int(self.sample_freq.get()))
        with nidaqmx.Task() as task:
            number_of_samples_per_channel=int(self.Ms_time.get())*int(self.sample_freq.get())
            self.read_data = np.zeros((6,number_of_samples_per_channel), dtype=float)
            task.ai_channels.add_ai_voltage_chan(self.device_name + "/ai0:5", terminal_config = self.mode, min_val=-10.0, max_val=10.0)
            # task.in_stream.input_buf_size=-1
            # task.in_stream.input_buf_size=357913941
            task.in_stream.input_buf_size=35000000
            # トリガーボタンが押されているかどうかで保存を開始するタイミングを変えている
            if self.triger_button.config('text')[-1] == 'Trigger OFF':        
                task.timing.cfg_samp_clk_timing(int(self.sample_freq.get()), u'', sample_mode=AcquisitionType.CONTINUOUS)
            else:
                task.timing.cfg_samp_clk_timing(int(self.sample_freq.get()), u'', active_edge=Edge.RISING, sample_mode=AcquisitionType.CONTINUOUS)                
                task.triggers.start_trigger.trig_type = TriggerType.DIGITAL_EDGE                
                # task.triggers.start_trigger.cfg_dig_edge_start_trig(self.device_name+"/PFI0", trigger_edge=Edge.RISING)
                task.triggers.start_trigger.cfg_dig_edge_start_trig(self.device_name+self.active_chans.get(), trigger_edge=Edge.RISING)
                self._trigger() #トリガーの初期化
            
            ai = AnalogMultiChannelReader(task.in_stream)
            ai.read_many_sample(self.read_data, number_of_samples_per_channel=number_of_samples_per_channel, timeout=20000)
            self.read_data_proofed = np.dot(self.calib_matrix,self.read_data)
            self.reseted_data = self.read_data_proofed.T-self.current_data
            self.save_time= datetime.datetime.now().strftime('%H%M%S') #ファイル名の先頭に時間を記すため
            np.savetxt('{}/{}_{}.csv'.format(self.dir_name.get(), self.save_time, self.save_name.get()), np.vstack((time,self.reseted_data.T)).T, delimiter=",", fmt='%.7f', header="Time, Fx, Fy, Fz, Mx, My, Mz")

if __name__ == "__main__":
    root = tk.Tk()
    root.configure(bg="white")
    app = Application(master = root).mainloop()