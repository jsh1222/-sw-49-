import tkinter as tk

def count_text(event=None):
    text = text_area.get("1.0", "end-1c")

    total = len(text)
    no_space = sum(1 for char in text if not char.isspace())
    words = len(text.split())
    lines = len(text.splitlines())

    total_label.config(text=f"전체 글자 수: {total}")
    space_label.config(text=f"공백 제외 글자 수: {no_space}")
    word_label.config(text=f"단어 수: {words}")
    line_label.config(text=f"줄 수: {lines}")

def clear_text():
    text_area.delete("1.0", tk.END)
    count_text()

window = tk.Tk()
window.title("Simple Text Counter")
window.geometry("500x400")

title = tk.Label(
    window,
    text="글자 수 세기 프로그램",
    font=("Arial", 18, "bold")
)
title.pack(pady=15)

text_area = tk.Text(window, width=50, height=10)
text_area.pack(pady=10)
text_area.bind("<KeyRelease>", count_text)

total_label = tk.Label(window, text="전체 글자 수: 0")
total_label.pack()

space_label = tk.Label(window, text="공백 제외 글자 수: 0")
space_label.pack()

word_label = tk.Label(window, text="단어 수: 0")
word_label.pack()
line_label = tk.Label(window, text="줄 수: 0")
line_label.pack()

clear_button = tk.Button(
    window,
    text="초기화",
    command=clear_text
)
clear_button.pack(pady=15)

window.mainloop()
