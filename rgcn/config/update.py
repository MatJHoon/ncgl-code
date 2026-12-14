from config.default import default_dict, instance_dict
from model.activation import activation
from run.utils import optim_dict, loss_dict
from step.utils import fingerprint, similarity

def check_in_list(key, value, list_: list):
    if value not in list_:
        string = ''
        for idx, instance in enumerate(list_):
            if idx != 0:
                string += ", "
            string += f'"{instance}"'
        raise Exception(f'{key}: {value} in config.yaml is not valid!'
                        f' Use one of {string}.')

def check_instance(key, value, type_: type, is_list: bool):
    if isinstance(value, list):
        if not is_list:
            raise Exception(f'{key} in config.yaml is not {list}')
        for idx, v in enumerate(value):
            if not isinstance(v, type_):
                if type_ is float and type(v) is int:
                    pass
                else:
                    raise Exception(f'{key}[{idx}] in config.yaml'
                                    f' is not {type_}')
    else:
        if is_list:
            raise Exception(f'{key} in config.yaml is should be {list}')
        if not isinstance(value, type_):
            if type_ is float and type(value) is int:
                pass
            else:
                raise Exception(f'{key} in config.yaml is not {type_}')

def check_and_update(config: dict, mode: str) -> dict:
    for (key, value) in default_dict[mode].items():

        if key not in config.keys():
            config.update({key: value})
        else:
            if config[key] is None:
                config.update({key: value})
            type_ = instance_dict[mode][key]['type']
            is_list = instance_dict[mode][key]['list']

            check_instance(key, config[key], type_, is_list)

            if key == 'aggr':
                check_in_list(key, config[key], ['add', 'mean', 'max'])
            if key == 'sc':
                check_in_list(key, config[key], ['gsc', 'no'])
            if key == 'act':
                check_in_list(key, config[key], activation.keys())
            if key == 'loss':
                check_in_list(key, config[key], loss_dict.keys())
            if key == 'optimizer':
                check_in_list(key, config[key], optim_dict.keys())
            if key == 'finger':
                check_in_list(key, config[key], fingerprint.keys())
            if key == 'simil':
                check_in_list(key, config[key], similarity.keys())
    return config

def main():
    check_in_list('aggr', 'abc', ['add', 'mean', 'max'])

if __name__ == '__main__':
    main()
