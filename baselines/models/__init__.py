# -*- coding: utf-8 -*-
# Time: 2023/6/20 11:54

import os
import importlib
import inspect


def get_all_models():
    """
    获取models目录下所有模型文件的名称列表
    
    遍历'models'目录下的所有文件，筛选出不是以'__'开头且包含'py'的Python文件，
    返回这些文件的文件名（不包含扩展名）列表
    
    Returns:
        list: 模型文件名列表，不包含 '__' 开头的特殊文件和非Python文件
    """
    return [model.split('.')[0] for model in os.listdir('models')
            if not model.find('__') > -1 and 'py' in model]


# 存储所有模型类的字典
names = {}
# 遍历所有模型文件
def _resolve_model_class(mod, model_key):
    """
    查找模块中声明的模型类，优先根据类的 NAME 属性匹配；若不存在，则回退到名称匹配。
    """
    target = model_key.replace('_', '').lower()

    # 优先使用模型类上显式声明的 NAME 属性，避免大小写不一致的问题
    for attr_name in dir(mod):
        attr = getattr(mod, attr_name)
        if inspect.isclass(attr):
            name_attr = getattr(attr, 'NAME', None)
            if isinstance(name_attr, str) and name_attr.replace('_', '').lower() == target:
                return attr

    # 回退到旧逻辑：根据属性名直接匹配
    attr_map = {x.lower(): x for x in dir(mod)}
    if target in attr_map:
        return getattr(mod, attr_map[target])

    raise KeyError(f'No matching model class found in module {mod.__name__} for key "{model_key}"')


for model in get_all_models():
    mod = importlib.import_module('models.' + model)
    names[model] = _resolve_model_class(mod, model)


def get_model(args, backbone, loss, transform):
    """
    根据参数获取对应的模型实例
    
    Args:
        args: 包含模型配置的参数对象
        backbone: 骨干网络
        loss: 损失函数
        transform: 数据变换
    
    Returns:
        对应的模型实例
    """
    # 如果模型类型为'base'，使用'joint'模型
    if args.model == 'base' or args.model == 'joint':
        return names['joint'](backbone, loss, args, transform)
    # 如果模型类型为'joint_wo_base'，同样使用'joint'模型
    elif args.model == 'joint_wo_base':
        return names['joint'](backbone, loss, args, transform)
    # 其他情况，使用指定的模型
    else:
        return names[args.model](backbone, loss, args, transform)


if __name__ == '__main__':
    # 测试函数，打印所有模型名称
    print(get_all_models())
