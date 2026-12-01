import tkinter as tk
import tkinter.ttk as ttk

class Utils():
    def __init__(self):
        self.attachment = None
    
    def check_window(self, title, message: list, ok_func=None):
        """実行確認ダイアログを表示する"""

        self.check = tk.Toplevel()
        self.check.title(title)
        self.check.geometry('300x200')
        self.check.grab_set()
        self.check.focus_set()
        self.check.attributes("-topmost", True)
        
        for txt in message:
            ttk.Label(self.check, text=txt, wraplength=260).pack(padx=10, pady=5)
        
        if ok_func == None:
            ok_func = lambda:print('', end='')
    
        self.check_button = ttk.Button(self.check, text='OK', command=lambda:[self.check.destroy(), ok_func()])
        self.check_button.pack(padx=10, pady=5)
        
        # ダイアログが閉じるまで待機
        self.check.wait_window(self.check)

    
    def check_window_close(self):
        """ダイアログを閉じる"""
        self.check.destroy()
    
    def select_attachment(self):
        """アタッチメントを選択する"""
        while self.attachment == None:
            self.check = tk.Toplevel()
            self.check.title("SELCT ATTACHMENT")
            self.check.geometry('400x100')
            self.check.grab_set()
            self.check.focus_set()
            self.check.attributes("-topmost", True)
            
            ttk.Label(self.check, text="現在のアタッチメントを選択してください", wraplength=260).pack(padx=10, pady=5)
            
            # フレーム
            frame = ttk.Frame(self.check)
            frame.pack(pady=10, padx=10)

            none_button = ttk.Button(frame, text='NONE', command=lambda:[self.check.destroy(), self.return_attachment('none')])
            none_button.pack(anchor=tk.W, padx=5, pady=5, side=tk.LEFT)
            blade_button = ttk.Button(frame, text='BUCKET', command=lambda:[self.check.destroy(), self.return_attachment('bucket')])
            blade_button.pack(anchor=tk.W, padx=5, pady=5, side=tk.LEFT)
            big_blade_button = ttk.Button(frame, text='BIG BLADE', command=lambda:[self.check.destroy(), self.return_attachment('big_blade')])
            big_blade_button.pack(anchor=tk.W, padx=5, pady=5, side=tk.LEFT)
            shovel_button = ttk.Button(frame, text='SHOVEL', command=lambda:[self.check.destroy(), self.return_attachment('shovel')])
            shovel_button.pack(anchor=tk.W, padx=5, pady=5, side=tk.LEFT)

            # ダイアログが閉じるまで待機
            self.check.wait_window(self.check)

        return self.attachment
    
    def return_attachment(self, attachment):
        """アタッチメントを返す"""
        self.attachment = attachment
        