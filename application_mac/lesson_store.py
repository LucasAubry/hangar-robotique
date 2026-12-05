import json
from pathlib import Path
import math
import os
import tempfile
from uuid import uuid4
from entrainement.lessons import validate
from entrainement import spatial_goal

class LessonStore:
    def __init__(self,path):
        self.path=Path(path);self.items={}
        if self.path.is_file():
            for item in json.loads(self.path.read_text())['actions']:
                if item.get('goal') == 'bring_cube_closer':
                    previous = item['learned']
                    item = spatial_goal.make(dict(metric='distance_xy', reference='robot_base', direction='min'))
                    # Legacy scores used a success threshold. Keep motor seeds for reevaluation.
                    item['learned'] = {slot: {'params': result['params']} for slot,result in previous.items() if 'params' in result}
                validate(item)
                self.items[item['id']]=item

    def write(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=self.path.parent,delete=False) as f:
            json.dump({'actions':list(self.items.values())},f,ensure_ascii=False)
        try:os.replace(f.name,self.path)
        finally:Path(f.name).unlink(missing_ok=True)

    def add(self,name,poses,goal):
        item={'id':uuid4().hex,'name':name,'poses':poses,'goal':goal,'learned':{}}
        validate(item);self.items[item['id']]=item
        try:self.write()
        except OSError:
            del self.items[item['id']];raise
        return item
