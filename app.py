import os
import jieba
from jieba import lcut, add_word
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
import numpy as np
from collections import Counter
from tensorflow import keras
from keras.models import load_model
from sklearn import metrics
import pandas as pd
from sklearn.model_selection import train_test_split
import re
import io
from sklearn.model_selection import train_test_split
import time

# ========== 基础配置 ==========
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, '../data')
TMP_DIR = os.path.join(BASE_DIR, '../tmp')

# ========== 1. 文本分类模型（10.3.1） ==========
def load_text_classification_model():
    # 预处理函数
    def open_file(filename, mode='r'):
        return open(filename, mode, encoding='utf-8', errors='ignore')

    def read_file(filename):
        contents, labels = [], []
        with open_file(filename) as f:
            for line in f:
                try:
                    label, content = line.strip().split('\t')
                    if content:
                        contents.append(list(content))
                        labels.append(label)
                except:
                    pass
        return contents, labels

    def read_vocab(vocab_dir):
        with open_file(vocab_dir) as fp:
            words = [i.strip() for i in fp.readlines()]
        word_to_id = dict(zip(words, range(len(words))))
        return words, word_to_id

    def read_category():
        categories = ['体育', '财经', '房产', '家居', '教育', '科技', '时尚', '时政', '游戏', '娱乐']
        cat_to_id = dict(zip(categories, range(len(categories))))
        return categories, cat_to_id

    def process_file(content, word_to_id, cat_to_id, max_length=600):
        data_id = [word_to_id[x] for x in list(content) if x in word_to_id]
        x_pad = keras.preprocessing.sequence.pad_sequences([data_id], max_length)
        return x_pad

    # 加载词表和类别
    vocab_dir = os.path.join(DATA_DIR, 'cnews.vocab.txt')
    if not os.path.exists(vocab_dir):
        return None, None, None, "词表文件不存在"
    words, word_to_id = read_vocab(vocab_dir)
    categories, cat_to_id = read_category()

    # 加载模型
    model_path = os.path.join(TMP_DIR, 'my_model.h5')
    if not os.path.exists(model_path):
        return None, None, None, "模型文件不存在"
    model = load_model(model_path)
    return model, word_to_id, categories, None

# 文本分类预测
def text_classify(sentence):
    model, word_to_id, categories, err = load_text_classification_model()
    if err:
        return {"error": err}
    x_pad = process_file(sentence, word_to_id, None)
    pred = model.predict(x_pad)[0]
    label = categories[np.argmax(pred)]
    score = float(pred[np.argmax(pred)])
    return {"label": label, "score": score}

# ========== 2. 情感分析模型（10.3.2） ==========
def load_sentiment_model():
    # 加载词表
    try:
        neg = pd.read_excel(os.path.join(DATA_DIR, 'neg.xls'), header=None, index_col=None)
        pos = pd.read_excel(os.path.join(DATA_DIR, 'pos.xls'), header=None, index_col=None)
        pos['mark'] = 1
        neg['mark'] = 0
        pn_all = pd.concat([pos, neg], ignore_index=True)
        pn_all[0] = pn_all[0].astype(str)
        cut_word = lambda x: list(jieba.cut(x))
        pn_all['words'] = pn_all[0].apply(cut_word)
        comment = pd.read_excel(os.path.join(DATA_DIR, 'sum.xls'))
        comment = comment[comment['rateContent'].notnull()]
        comment['words'] = comment['rateContent'].apply(cut_word)
        pn_comment = pd.concat([pn_all['words'], comment['words']], ignore_index=True)
        w = []
        for i in pn_comment:
            w.extend(i)
        dicts = pd.DataFrame(pd.Series(w).value_counts())
        dicts['id'] = list(range(1, len(dicts)+1))
    except Exception as e:
        return None, None, f"数据加载失败: {str(e)}"

    # 加载模型
    model_path = os.path.join(TMP_DIR, 'sentiment_model.h5')
    if not os.path.exists(model_path):
        return None, None, "情感模型文件不存在"
    model = load_model(model_path)
    return model, dicts, None

# 情感分析预测
def sentiment_analysis(sentence):
    model, dicts, err = load_sentiment_model()
    if err:
        return {"error": err}
    cut_word = lambda x: list(jieba.cut(x))
    words = cut_word(sentence)
    sent = [dicts['id'].get(w, 0) for w in words]
    maxlen = 50
    sent = keras.preprocessing.sequence.pad_sequences([sent], maxlen=maxlen)
    pred = model.predict(sent)[0][0]
    sentiment = "正面" if pred > 0.5 else "负面"
    return {"sentiment": sentiment, "confidence": float(pred)}

# ========== 3. Seq2Seq机器翻译模型（10.4） ==========
def load_translation_model():
    # 预处理函数
    def preprocess_sentence(w):
        w = re.sub(r'([?.!,])', r' \1 ', w)
        w = re.sub(r"[' ']+", ' ', w)
        w = '<start> ' + w + ' <end>'
        return w

    def create_dataset(path, num_examples):
        lines = io.open(path, encoding='UTF-8').read().strip().split('\n')
        word_pairs = [[preprocess_sentence(w) for w in l.split('\t')] for l in lines[:num_examples]]
        return zip(*word_pairs)

    def tokenize(lang):
        lang_tokenizer = tf.keras.preprocessing.text.Tokenizer(filters='')
        lang_tokenizer.fit_on_texts(lang)
        tensor = lang_tokenizer.texts_to_sequences(lang)
        tensor = tf.keras.preprocessing.sequence.pad_sequences(tensor, padding='post')
        return tensor, lang_tokenizer

    def load_dataset(path, num_examples=None):
        targ_lang, inp_lang = create_dataset(path, num_examples)
        input_tensor, inp_lang_tokenizer = tokenize(inp_lang)
        target_tensor, targ_lang_tokenizer = tokenize(targ_lang)
        return input_tensor, target_tensor, inp_lang_tokenizer, targ_lang_tokenizer

    # 加载数据
    path_to_file = os.path.join(DATA_DIR, 'en-ch.txt')
    if not os.path.exists(path_to_file):
        return None, None, None, None, "翻译数据文件不存在"
    num_examples = 2000
    input_tensor, target_tensor, inp_lang, targ_lang = load_dataset(path_to_file, num_examples)
    max_length_targ = max(len(t) for t in target_tensor)
    max_length_inp = max(len(t) for t in input_tensor)

    # 模型参数
    BATCH_SIZE = 64
    embedding_dim = 256
    units = 1024
    vocab_inp_size = len(inp_lang.word_index) + 1
    vocab_tar_size = len(targ_lang.word_index) + 1

    # 编码器
    class Encoder(tf.keras.Model):
        def __init__(self, vocab_size, embedding_dim, enc_units, batch_sz):
            super(Encoder, self).__init__()
            self.batch_sz = batch_sz
            self.enc_units = enc_units
            self.embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim)
            self.gru = tf.keras.layers.GRU(self.enc_units, return_sequences=True, return_state=True, recurrent_initializer='glorot_uniform')
        def call(self, x, hidden):
            x = self.embedding(x)
            output, state = self.gru(x, initial_state=hidden)
            return output, state
        def initialize_hidden_state(self):
            return tf.zeros((self.batch_sz, self.enc_units))

    # 注意力机制
    class BahdanauAttention(tf.keras.layers.Layer):
        def __init__(self, units):
            super(BahdanauAttention, self).__init__()
            self.W1 = tf.keras.layers.Dense(units)
            self.W2 = tf.keras.layers.Dense(units)
            self.V = tf.keras.layers.Dense(1)
        def call(self, query, values):
            hidden_with_time_axis = tf.expand_dims(query, 1)
            score = self.V(tf.nn.tanh(self.W1(values) + self.W2(hidden_with_time_axis)))
            attention_weights = tf.nn.softmax(score, axis=1)
            context_vector = attention_weights * values
            context_vector = tf.reduce_sum(context_vector, axis=1)
            return context_vector, attention_weights

    # 解码器
    class Decoder(tf.keras.Model):
        def __init__(self, vocab_size, embedding_dim, dec_units, batch_sz):
            super(Decoder, self).__init__()
            self.batch_sz = batch_sz
            self.dec_units = dec_units
            self.embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim)
            self.gru = tf.keras.layers.GRU(self.dec_units, return_sequences=True, return_state=True, recurrent_initializer='glorot_uniform')
            self.fc = tf.keras.layers.Dense(vocab_size)
            self.attention = BahdanauAttention(self.dec_units)
        def call(self, x, hidden, enc_output):
            context_vector, attention_weights = self.attention(hidden, enc_output)
            x = self.embedding(x)
            x = tf.concat([tf.expand_dims(context_vector, 1), x], axis=-1)
            output, state = self.gru(x)
            output = tf.reshape(output, (-1, output.shape[2]))
            x = self.fc(output)
            return x, state, attention_weights

    # 加载模型
    encoder = Encoder(vocab_inp_size, embedding_dim, units, 1)
    decoder = Decoder(vocab_tar_size, embedding_dim, units, 1)
    checkpoint_dir = os.path.join(TMP_DIR, 'training_checkpoints')
    checkpoint = tf.train.Checkpoint(optimizer=tf.keras.optimizers.Adam(), encoder=encoder, decoder=decoder)
    latest_ckpt = tf.train.latest_checkpoint(checkpoint_dir)
    if not latest_ckpt:
        return None, None, None, None, "翻译模型检查点不存在"
    checkpoint.restore(latest_ckpt).expect_partial()

    return encoder, decoder, inp_lang, targ_lang, (max_length_inp, max_length_targ)

# 翻译预测
def translate(sentence):
    encoder, decoder, inp_lang, targ_lang, (max_length_inp, max_length_targ) = load_translation_model()
    if not encoder:
        return {"error": "模型加载失败"}

    def evaluate(sentence):
        attention_plot = np.zeros((max_length_targ, max_length_inp))
        sentence = preprocess_sentence(sentence)
        inputs = [inp_lang.word_index[i] for i in sentence.split(' ')]
        inputs = tf.keras.preprocessing.sequence.pad_sequences([inputs], maxlen=max_length_inp, padding='post')
        inputs = tf.convert_to_tensor(inputs)
        result = ''
        hidden = [tf.zeros((1, 1024))]
        enc_out, enc_hidden = encoder(inputs, hidden)
        dec_hidden = enc_hidden
        dec_input = tf.expand_dims([targ_lang.word_index['<start>']], 0)
        for t in range(max_length_targ):
            predictions, dec_hidden, attention_weights = decoder(dec_input, dec_hidden, enc_out)
            predicted_id = tf.argmax(predictions[0]).numpy()
            result += targ_lang.index_word[predicted_id] + ' '
            if targ_lang.index_word[predicted_id] == '<end>':
                return result
            dec_input = tf.expand_dims([predicted_id], 0)
        return result

    def preprocess_sentence(w):
        w = re.sub(r'([?.!,])', r' \1 ', w)
        w = re.sub(r"[' ']+", ' ', w)
        w = '<start> ' + w + ' <end>'
        return w

    result = evaluate(sentence)
    result = result.replace('<end>', '').strip()
    return {"input": sentence, "translation": result}

# ========== Flask Web 服务 ==========
app = Flask(__name__, static_url_path='/static')

# 原有聊天接口
@app.route('/message', methods=['POST'])
def reply():
    try:
        if request.is_json:
            req_msg = request.get_json().get('msg', '')
        else:
            req_msg = request.form.get('msg', '')
        if not req_msg:
            return jsonify({'text': '请输入消息'})
        # 这里可以替换为你原有的聊天逻辑
        res_msg = f"收到消息：{req_msg}"
        return jsonify({'text': res_msg})
    except Exception as e:
        return jsonify({'text': f'错误：{str(e)}'}), 500

# 新增文本分类接口
@app.route('/classify', methods=['POST'])
def classify():
    try:
        if request.is_json:
            req_msg = request.get_json().get('text', '')
        else:
            req_msg = request.form.get('text', '')
        if not req_msg:
            return jsonify({'error': '请输入文本'})
        result = text_classify(req_msg)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 新增情感分析接口
@app.route('/sentiment', methods=['POST'])
def sentiment():
    try:
        if request.is_json:
            req_msg = request.get_json().get('text', '')
        else:
            req_msg = request.form.get('text', '')
        if not req_msg:
            return jsonify({'error': '请输入文本'})
        result = sentiment_analysis(req_msg)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 新增翻译接口
@app.route('/translate', methods=['POST'])
def translate_api():
    try:
        if request.is_json:
            req_msg = request.get_json().get('text', '')
        else:
            req_msg = request.form.get('text', '')
        if not req_msg:
            return jsonify({'error': '请输入文本'})
        result = translate(req_msg)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 首页
@app.route("/")
def index():
    return """
    <h1>NLP服务接口已启动</h1>
    <p>1. 聊天接口：POST /message，参数：msg</p>
    <p>2. 文本分类：POST /classify，参数：text</p>
    <p>3. 情感分析：POST /sentiment，参数：text</p>
    <p>4. 机器翻译：POST /translate，参数：text</p>
    """

if __name__ == '__main__':
    tf.config.run_functions_eagerly(True)
    app.run(host='127.0.0.1', port=8808, debug=True)