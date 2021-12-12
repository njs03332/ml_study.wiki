### class method and static method
@classmethod - load_dataset_and_load_vectorizer: 새로운 객체 생성 시
@staticmethod - load_dataset_and_load_vectorizer: 객체 재사용 시 

python의 3가지 method
1. static method: 인스턴스화 하지 않고 메소드를 호출 할 수 있음. 독립적으로 사용되기 때문에 다른 속성에 액세스하거나 해당 클래스 내의 다른 메소드를 호출 할 수 없음.
2. class method: 인스턴스화 하지 않고 메소드를 호출 할 수 있음.  다른 메소드 및 클래스 속성에 액세스 할 수 있는 기능에 의존하지만 인스턴스 속성은 없음.
3. instance: 인스턴스화 했을때만 호출이 가능. self를 통해 해당 클래스의 모든 속성에 액세스 할 수 있음.

static method과 class method을 굳이 나누는 이유는? 
- static method은 객체 필드와 독립적이지만 로직상 클래스내에 포함되는 메서드에 사용
- 보통 클래스 속성에 엑세스할 필요가 있을 때는 class method를, 이를 엑세스할 필요가 없을 때는 static method를 사용
<br>

### cls, self 차이
메소드 타입의 차이. instance 매소드를 사용하면 self 키워드를 사용하고 class 매소드를 사용하면 cls 키워드를 사용
static 매소드는 속성에 접근할 수 없기 때문에 사용하는 키워드가 없음.

```python
class Cs:
    
    @staticmethod
    def static_method():
        print("Static method")
 
    @classmethod
    def class_method(cls):
        print("Class method")
 
    def instance_method(self):
        print("Instance method")
 
i = Cs()
Cs.static_method()
Cs.class_method()
i.instance_method() 
```
<br>

### Python Convention
_(언더스코어)와 __(더블언더스코어) 차이

- 둘 다 클래스 내에서 private하게 사용할 것이니 외부에서 접근하지 말라는 의미
- 그러나 _(언더스코어)는 접근 제한을 권유하되 강제하진 않음 - semiprivate
- __(더블언더스코어)는 접근 자체를 강제함 - superprivate

```python
class MyClass():
	def __init__(self):
		self._semiprivate = “Hello”
		self.__superprivate = “,, world!”
— 
	
from MyClass import *
mc = MyClass()
print(mc._semiprivate) # “Hello”
print(mc.__superprivate) # Error
```
<br>


### string.punctuation
string.punctuation: 구두점 모음 string

```python
# command
print(string.punctuation, '\ntype: ', type(string.punctuation))

# output
!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~ 
type:  <class 'str'>
```

<br>

### unpacking **
* '**'를 사용하지 않는 다면, a=1, b=2 와 같은 지정을 통해 넘겨줘야만 한다
<br>-> ** 를 사용함으로써 코드가 간결해짐

```python3
dict_ = {'a': 1, 'b': 2}

def function_return_json(d):
    return function_print(**d)

def function_print(a, b):
    print(a, b)
    
function_return_json(dict_)

# output
1 2
```
