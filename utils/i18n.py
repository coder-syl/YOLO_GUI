"""
国际化模块 - 支持多语言切换
"""
import json
import os
from typing import Dict


class Translator:
    """翻译器类"""
    
    def __init__(self, language: str = 'en'):
        """
        初始化翻译器
        
        Args:
            language: 语言代码 ('en' 或 'zh')
        """
        self.language = language
        self.translations: Dict[str, Dict[str, str]] = {}
        self.load_translations()
    
    def load_translations(self):
        """加载翻译文件"""
        # 获取当前工作目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        lang_file = os.path.join(current_dir, 'i18n', f'{self.language}.json')
        if os.path.exists(lang_file):
            with open(lang_file, 'r', encoding='utf-8') as f:
                self.translations = json.load(f)
        else:
            # 如果文件不存在，使用空字典
            self.translations = {}
    
    def set_language(self, language: str):
        """
        设置语言
        
        Args:
            language: 语言代码 ('en' 或 'zh')
        """
        if language in ['en', 'zh']:
            self.language = language
            self.load_translations()
    
    def translate(self, key: str, default: str = None) -> str:
        """
        翻译文本
        
        Args:
            key: 翻译键
            default: 默认值（如果找不到翻译）
        
        Returns:
            翻译后的文本
        """
        # 支持嵌套键，例如 "menu.media"
        keys = key.split('.')
        value = self.translations
        
        try:
            for k in keys:
                value = value[k]
            return value if isinstance(value, str) else (default or key)
        except (KeyError, TypeError):
            return default or key
    
    def tr(self, key: str, default: str = None) -> str:
        """
        翻译文本的简写方法
        
        Args:
            key: 翻译键
            default: 默认值
        
        Returns:
            翻译后的文本
        """
        return self.translate(key, default)


# 全局翻译器实例
_translator = Translator('en')


def get_translator() -> Translator:
    """获取全局翻译器实例"""
    return _translator


def set_language(language: str):
    """
    设置全局语言
    
    Args:
        language: 语言代码 ('en' 或 'zh')
    """
    global _translator
    _translator.set_language(language)


def tr(key: str, default: str = None) -> str:
    """
    翻译文本的全局函数
    
    Args:
        key: 翻译键
        default: 默认值
    
    Returns:
        翻译后的文本
    """
    return _translator.tr(key, default)

